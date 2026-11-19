//! Pacing of packet transmissions.

use crate::{Duration, Instant};

use tracing::warn;

/// A simple token-bucket pacer
///
/// The pacer's capacity is derived on a fraction of the window it is given (the congestion window, or
/// `window_for_rate` of the controller's pacing rate) which can be sent in regular intervals
/// Once the bucket is empty, further transmission is blocked.
/// The bucket refills at a rate slightly faster
/// than one congestion window per RTT, as recommended in
/// <https://tools.ietf.org/html/draft-ietf-quic-recovery-34#section-7.7>
pub(super) struct Pacer {
    capacity: u64,
    last_window: u64,
    last_mtu: u16,
    tokens: u64,
    prev: Instant,
    /// The deadline `delay` returned last, until the next refill or until the pacing timer expired without one (`wait_over`)
    waiting: Option<Instant>,
    pub(super) counters: PacerCounters,
}

/// What the pacer's full bucket cost so far, for the connection's statistics. A sender that does not drain the bucket in time
/// loses the credit of the time beyond it. `late_*` count the refills that end a pacing wait at or after its deadline: the timer,
/// or the task behind it, came that late. Every other gap (the timer expired but the congestion window or a loss probe kept the
/// sender from the pacer, the driver's yield, nothing to send) is in `discarded` alone, a wake both late and window-blocked too.
#[derive(Debug, Default, Copy, Clone)]
pub(super) struct PacerCounters {
    /// Bytes of send credit dropped because the bucket was full when it was refilled
    pub(super) discarded: u64,
    /// The part of `discarded` dropped at a refill that ended a pacing wait at or after its deadline
    pub(super) discarded_late: u64,
    /// Refills that ended a pacing wait at or after its deadline
    pub(super) late_wakes: u64,
    /// Time between the deadline and the wake, summed over `late_wakes`
    pub(super) late: Duration,
}

impl Pacer {
    /// Obtains a new [`Pacer`].
    pub(super) fn new(smoothed_rtt: Duration, window: u64, mtu: u16, now: Instant) -> Self {
        let capacity = optimal_capacity(smoothed_rtt, window, mtu);
        Self {
            capacity,
            last_window: window,
            last_mtu: mtu,
            tokens: capacity,
            prev: now,
            waiting: None,
            counters: PacerCounters::default(),
        }
    }

    /// The pacing timer expired and the sender did not come to the pacer (window-blocked, loss probe): the gap until it does is
    /// not the timer's lateness. A sender that did come has ended the wait in `delay` before the timer is handled.
    pub(super) fn wait_over(&mut self) {
        self.waiting = None;
    }

    /// Record that a packet has been transmitted.
    pub(super) fn on_transmit(&mut self, packet_length: u16) {
        self.tokens = self.tokens.saturating_sub(packet_length.into())
    }

    /// Return how long we need to wait before sending `bytes_to_send`
    ///
    /// If we can send a packet right away, this returns `None`. Otherwise, returns `Some(d)`,
    /// where `d` is the time before this function should be called again.
    ///
    /// The 5/4 ratio used here comes from the suggestion that N = 1.25 in the draft IETF RFC for
    /// QUIC.
    pub(super) fn delay(
        &mut self,
        smoothed_rtt: Duration,
        bytes_to_send: u64,
        mtu: u16,
        window: u64,
        now: Instant,
    ) -> Option<Instant> {
        debug_assert_ne!(
            window, 0,
            "zero-sized congestion control window is nonsense"
        );

        if window != self.last_window || mtu != self.last_mtu {
            self.capacity = optimal_capacity(smoothed_rtt, window, mtu);

            // Clamp the tokens
            self.tokens = self.capacity.min(self.tokens);
            self.last_window = window;
            self.last_mtu = mtu;
        }

        // if we can already send a packet, there is no need for delay
        if self.tokens >= bytes_to_send {
            return None;
        }

        // we disable pacing for extremely large windows
        if window > u64::from(u32::MAX) {
            return None;
        }

        let window = window as u32;

        let time_elapsed = now.checked_duration_since(self.prev).unwrap_or_else(|| {
            warn!("received a timestamp early than a previous recorded time, ignoring");
            Default::default()
        });

        if smoothed_rtt.as_nanos() == 0 {
            return None;
        }

        let elapsed_rtts = time_elapsed.as_secs_f64() / smoothed_rtt.as_secs_f64();
        let new_tokens = window as f64 * REFILL_RATIO * elapsed_rtts;
        let refilled = self.tokens.saturating_add(new_tokens as _);
        let dropped = refilled.saturating_sub(self.capacity);
        self.counters.discarded = self.counters.discarded.saturating_add(dropped);
        if let Some(late) = self.waiting.take().and_then(|deadline| now.checked_duration_since(deadline)) {
            self.counters.discarded_late = self.counters.discarded_late.saturating_add(dropped);
            self.counters.late_wakes += 1;
            self.counters.late = self.counters.late.saturating_add(late);
        }
        self.tokens = refilled.min(self.capacity);

        self.prev = now;

        // if we can already send a packet, there is no need for delay
        if self.tokens >= bytes_to_send {
            return None;
        }

        let unscaled_delay = smoothed_rtt
            .checked_mul((bytes_to_send.max(self.capacity) - self.tokens) as _)
            .unwrap_or(Duration::MAX)
            / window;

        // divisions come before multiplications to prevent overflow
        // this is the time at which the pacing window becomes empty
        let deadline = self.prev + (unscaled_delay / 5) * 4;
        self.waiting = Some(deadline);
        Some(deadline)
    }
}

/// Windows released per smoothed RTT (`delay` waits the matching `* 4 / 5` of an RTT per window)
const REFILL_RATIO: f64 = 1.25;

/// The window for which `Pacer::delay` releases `bytes_per_s`
pub(super) fn window_for_rate(bytes_per_s: u64, smoothed_rtt: Duration) -> u64 {
    ((bytes_per_s as f64 * smoothed_rtt.as_secs_f64() / REFILL_RATIO) as u64).max(1)
}

/// Calculates a pacer capacity for a certain window and RTT
///
/// The goal is to emit a burst (of size `capacity`) in timer intervals
/// which compromise between
/// - ideally distributing datagrams over time
/// - constantly waking up the connection to produce additional datagrams
///
/// Too short burst intervals means we will never meet them since the timer
/// accuracy in user-space is not high enough. If we miss the interval by more
/// than 25%, we will lose that part of the congestion window since no additional
/// tokens for the extra-elapsed time can be stored.
///
/// Too long burst intervals make pacing less effective.
fn optimal_capacity(smoothed_rtt: Duration, window: u64, mtu: u16) -> u64 {
    let rtt = smoothed_rtt.as_nanos().max(1);

    let capacity = ((window as u128 * BURST_INTERVAL_NANOS) / rtt) as u64;

    // Small bursts are less efficient (no GSO), could increase latency and don't effectively
    // use the channel's buffer capacity. Large bursts might block the connection on sending.
    capacity.clamp(MIN_BURST_SIZE * mtu as u64, MAX_BURST_SIZE * mtu as u64)
}

/// The burst interval
///
/// The capacity will we refilled in 4/5 of that time.
/// 2ms is chosen here since framework timers might have 1ms precision.
/// If kernel-level pacing is supported later a higher time here might be
/// more applicable.
const BURST_INTERVAL_NANOS: u128 = 2_000_000; // 2ms

/// Allows some usage of GSO, and doesn't slow down the handshake.
const MIN_BURST_SIZE: u64 = 10;

/// Creating 256 packets took 1ms in a benchmark, so larger bursts don't make sense.
const MAX_BURST_SIZE: u64 = 256;

#[cfg(test)]
mod tests {
    #[test]
    fn window_for_rate_releases_the_rate() {
        let rate = 12_500_000u64; // 100 Mbit/s
        for rtt_us in [100u64, 10_000, 300_000] {
            let rtt = Duration::from_micros(rtt_us);
            let w = window_for_rate(rate, rtt);
            let per_s = w as f64 * REFILL_RATIO / rtt.as_secs_f64();
            assert!((per_s / rate as f64 - 1.0).abs() < 0.01, "rtt {rtt_us} us: {per_s} B/s");
        }
    }

    use super::*;

    /// The credit of the time beyond a full bucket is counted as dropped; a refill that ends a pacing wait is counted late by
    /// its time past the deadline; a refill before the deadline, a gap without a wait and a gap after the timer expired are not.
    #[test]
    fn counts_the_credit_dropped_at_a_full_bucket() {
        let (rtt, mtu, rate) = (Duration::from_millis(80), 1200u16, 12_500_000u64); // 100 Mbit/s: bucket 20,000 B = 1.6 ms
        let window = window_for_rate(rate, rtt);
        let drain = |p: &mut Pacer| {
            while p.tokens >= mtu as u64 {
                p.on_transmit(mtu);
            }
        };
        let t0 = Instant::now();
        let mut p = Pacer::new(rtt, window, mtu, t0);
        drain(&mut p);
        // a pacing wait, woken 3 ms after its deadline: 3 ms of credit dropped, counted late
        let deadline = p.delay(rtt, mtu as u64, mtu, window, t0).expect("empty bucket");
        let wake = deadline + Duration::from_millis(3);
        assert!(p.delay(rtt, mtu as u64, mtu, window, wake).is_none());
        let c = p.counters;
        assert!(c.discarded.abs_diff(rate * 3 / 1000) < 20, "dropped {}", c.discarded);
        assert_eq!((c.discarded_late, c.late_wakes, c.late), (c.discarded, 1, Duration::from_millis(3)));
        assert_eq!(p.tokens, p.capacity);
        // a wake before the deadline (an ACK): nothing dropped, not late
        drain(&mut p);
        let deadline = p.delay(rtt, mtu as u64, mtu, window, wake).expect("empty bucket");
        let early = wake + (deadline - wake) / 2;
        assert!(p.delay(rtt, mtu as u64, mtu, window, early).is_none());
        assert_eq!((p.counters.discarded, p.counters.late_wakes), (c.discarded, 1));
        // drained, then 10 ms with no pacing wait set (the driver's yield): dropped, not late
        drain(&mut p);
        let room = p.capacity - p.tokens;
        assert!(p.delay(rtt, mtu as u64, mtu, window, early + Duration::from_millis(10)).is_none());
        let gap = p.counters.discarded - c.discarded;
        assert!(gap.abs_diff(rate / 100 - room) < 20, "dropped {gap}, room {room}");
        assert_eq!((p.counters.discarded_late, p.counters.late_wakes), (c.discarded_late, 1));
        // a pacing wait whose timer expired while the window was closed, the pacer reached 10 ms later: dropped, not late
        drain(&mut p);
        let before = p.counters.discarded;
        let deadline = p.delay(rtt, mtu as u64, mtu, window, early + Duration::from_millis(10)).expect("empty bucket");
        p.wait_over();
        assert!(p.delay(rtt, mtu as u64, mtu, window, deadline + Duration::from_millis(10)).is_none());
        assert!((p.counters.discarded - before).abs_diff(rate / 100) < 20);
        assert_eq!((p.counters.discarded_late, p.counters.late_wakes), (c.discarded_late, 1));
    }

    #[test]
    fn does_not_panic_on_bad_instant() {
        let old_instant = Instant::now();
        let new_instant = old_instant + Duration::from_micros(15);
        let rtt = Duration::from_micros(400);

        assert!(
            Pacer::new(rtt, 30000, 1500, new_instant)
                .delay(Duration::from_micros(0), 0, 1500, 1, old_instant)
                .is_none()
        );
        assert!(
            Pacer::new(rtt, 30000, 1500, new_instant)
                .delay(Duration::from_micros(0), 1600, 1500, 1, old_instant)
                .is_none()
        );
        assert!(
            Pacer::new(rtt, 30000, 1500, new_instant)
                .delay(Duration::from_micros(0), 1500, 1500, 3000, old_instant)
                .is_none()
        );
    }

    #[test]
    fn derives_initial_capacity() {
        let window = 2_000_000;
        let mtu = 1500;
        let rtt = Duration::from_millis(50);
        let now = Instant::now();

        let pacer = Pacer::new(rtt, window, mtu, now);
        assert_eq!(
            pacer.capacity,
            (window as u128 * BURST_INTERVAL_NANOS / rtt.as_nanos()) as u64
        );
        assert_eq!(pacer.tokens, pacer.capacity);

        let pacer = Pacer::new(Duration::from_millis(0), window, mtu, now);
        assert_eq!(pacer.capacity, MAX_BURST_SIZE * mtu as u64);
        assert_eq!(pacer.tokens, pacer.capacity);

        let pacer = Pacer::new(rtt, 1, mtu, now);
        assert_eq!(pacer.capacity, MIN_BURST_SIZE * mtu as u64);
        assert_eq!(pacer.tokens, pacer.capacity);
    }

    #[test]
    fn adjusts_capacity() {
        let window = 2_000_000;
        let mtu = 1500;
        let rtt = Duration::from_millis(50);
        let now = Instant::now();

        let mut pacer = Pacer::new(rtt, window, mtu, now);
        assert_eq!(
            pacer.capacity,
            (window as u128 * BURST_INTERVAL_NANOS / rtt.as_nanos()) as u64
        );
        assert_eq!(pacer.tokens, pacer.capacity);
        let initial_tokens = pacer.tokens;

        pacer.delay(rtt, mtu as u64, mtu, window * 2, now);
        assert_eq!(
            pacer.capacity,
            (2 * window as u128 * BURST_INTERVAL_NANOS / rtt.as_nanos()) as u64
        );
        assert_eq!(pacer.tokens, initial_tokens);

        pacer.delay(rtt, mtu as u64, mtu, window / 2, now);
        assert_eq!(
            pacer.capacity,
            (window as u128 / 2 * BURST_INTERVAL_NANOS / rtt.as_nanos()) as u64
        );
        assert_eq!(pacer.tokens, initial_tokens / 2);

        pacer.delay(rtt, mtu as u64, mtu * 2, window, now);
        assert_eq!(
            pacer.capacity,
            (window as u128 * BURST_INTERVAL_NANOS / rtt.as_nanos()) as u64
        );

        pacer.delay(rtt, mtu as u64, 20_000, window, now);
        assert_eq!(pacer.capacity, 20_000_u64 * MIN_BURST_SIZE);
    }

    #[test]
    fn computes_pause_correctly() {
        let window = 2_000_000u64;
        let mtu = 1000;
        let rtt = Duration::from_millis(50);
        let old_instant = Instant::now();

        let mut pacer = Pacer::new(rtt, window, mtu, old_instant);
        let packet_capacity = pacer.capacity / mtu as u64;

        for _ in 0..packet_capacity {
            assert_eq!(
                pacer.delay(rtt, mtu as u64, mtu, window, old_instant),
                None,
                "When capacity is available packets should be sent immediately"
            );

            pacer.on_transmit(mtu);
        }

        let pace_duration = Duration::from_nanos((BURST_INTERVAL_NANOS * 4 / 5) as u64);

        assert_eq!(
            pacer
                .delay(rtt, mtu as u64, mtu, window, old_instant)
                .expect("Send must be delayed")
                .duration_since(old_instant),
            pace_duration
        );

        // Refill half of the tokens
        assert_eq!(
            pacer.delay(
                rtt,
                mtu as u64,
                mtu,
                window,
                old_instant + pace_duration / 2
            ),
            None
        );
        assert_eq!(pacer.tokens, pacer.capacity / 2);

        for _ in 0..packet_capacity / 2 {
            assert_eq!(
                pacer.delay(rtt, mtu as u64, mtu, window, old_instant),
                None,
                "When capacity is available packets should be sent immediately"
            );

            pacer.on_transmit(mtu);
        }

        // Refill all capacity by waiting more than the expected duration
        assert_eq!(
            pacer.delay(
                rtt,
                mtu as u64,
                mtu,
                window,
                old_instant + pace_duration * 3 / 2
            ),
            None
        );
        assert_eq!(pacer.tokens, pacer.capacity);
    }
}
