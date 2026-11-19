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
///
/// A sender that pacing alone held and that comes back after the bucket is full (a late wake from a pacing wait, the driver's
/// yield, a queued task) keeps the credit of that time (`carried`), after QUICHE's `PacingSender::OnPacketSent` ("Make up for
/// lost time since pacing throttles the sending" / "Stop making up for lost time if underlying sender prevents sending"): a
/// pacing wait ends when the bucket is full, so without it every late return costs rate. As there, the credit is given up,
/// and the time not made up, when the congestion window blocks the sender or it has nothing to send (`stop_catch_up`);
/// unlike there, it is bounded (`MAX_CATCH_UP`; QUICHE makes up all the lost time).
pub(super) struct Pacer {
    capacity: u64,
    last_window: u64,
    last_mtu: u16,
    tokens: u64,
    prev: Instant,
    /// The deadline `delay` returned last, until the next refill or until the pacing timer is handled (`wait_over`)
    waiting: Option<Instant>,
    /// Bytes of credit that did not fit the bucket while pacing alone held the sender, added at the next refills
    carried: u64,
    /// The congestion window blocked the sender or it had nothing to send since the last refill (`stop_catch_up`): the time
    /// since then is not made up
    released: bool,
    pub(super) counters: PacerCounters,
}

/// What the pacer's full bucket cost so far, for the connection's statistics. A sender that does not drain the bucket in time
/// loses the credit of the time beyond it, except the first `MAX_CATCH_UP` of a gap in which pacing alone held it.
/// `late_wakes` and `late` describe the refills that end a pacing wait at or after its deadline: the timer, or the task
/// behind it, came that late.
#[derive(Debug, Default, Copy, Clone)]
pub(super) struct PacerCounters {
    /// Bytes of send credit dropped because the bucket was full when it was refilled
    pub(super) discarded: u64,
    /// The part of `discarded` dropped although pacing alone held the sender (or its socket was not writable): its lateness
    /// beyond `MAX_CATCH_UP`. The rest of `discarded`, less `given_up`, is the gaps between two refills in which the
    /// congestion window blocked the sender or it had nothing to send at some point, and a connection's first refill.
    pub(super) discarded_late: u64,
    /// The part of `discarded` that was kept for a late sender and given up unsent (`stop_catch_up`)
    pub(super) given_up: u64,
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
            carried: 0,
            released: true,
            counters: PacerCounters::default(),
        }
    }

    /// The pacing timer was handled. A sender that came to the pacer has ended the wait in `delay` before (the driver transmits
    /// before it handles the timer that woke it); if it did not come (window-blocked, loss probe), the gap until it does is
    /// not the timer's lateness. `carried` stays: the driver handles the timer between two parts of the same late burst.
    pub(super) fn wait_over(&mut self) {
        self.waiting = None;
    }

    /// The congestion window blocks the sender, or it has nothing to send: pacing does not hold it, so what is still carried
    /// is given up and counted (`given_up`), and the time until the next refill is not made up.
    pub(super) fn stop_catch_up(&mut self) {
        self.released = true;
        self.counters.discarded = self.counters.discarded.saturating_add(self.carried);
        self.counters.given_up = self.counters.given_up.saturating_add(self.carried);
        self.carried = 0;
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
        let late = self.waiting.take().and_then(|deadline| now.checked_duration_since(deadline));
        let credit = self.tokens.saturating_add(new_tokens as _).saturating_add(self.carried);
        let over = credit.saturating_sub(self.capacity);
        // What does not fit the bucket is kept for the next refills, up to MAX_CATCH_UP at the pacing rate, when pacing alone
        // held the sender since the last refill; else it is dropped (`stop_catch_up` has given up what was carried).
        let held = !std::mem::take(&mut self.released);
        let keep = match held {
            true => (window as f64 * REFILL_RATIO * MAX_CATCH_UP.as_secs_f64() / smoothed_rtt.as_secs_f64()) as u64,
            false => 0,
        };
        self.carried = over.min(keep);
        let dropped = over - self.carried;
        self.counters.discarded = self.counters.discarded.saturating_add(dropped);
        if held {
            self.counters.discarded_late = self.counters.discarded_late.saturating_add(dropped);
        }
        if let Some(late) = late {
            self.counters.late_wakes += 1;
            self.counters.late = self.counters.late.saturating_add(late);
        }
        self.tokens = credit.min(self.capacity);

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

/// The time past a full bucket whose credit a sender held by pacing alone keeps. Purpose: a timer or a queued task a few ms
/// late must not cost rate, while a stalled process must not release a long burst into the path's queue. Sized from the
/// relay's connection log (`output/checks/2026-11-20_pacer_credit`, 10 and 30 viewers at 120 Mbit/s): wakes from a pacing wait
/// came 0.85-1.7 ms late on average and cost up to 29 of 120 Mbit/s; 5 ms is three times the largest mean and, at the rate,
/// under the smallest queue in use (200 kB = 13 ms at 120 Mbit/s). Range: tokens left at a yield, a bucket and 5 ms at the
/// rate (123 kB at 120 Mbit/s) stay under that queue up to a pacing rate of about 200 Mbit/s; above it, on a smaller queue,
/// or when `pacer_discarded_late_bytes` (the credit beyond this bound) is large, size it again.
const MAX_CATCH_UP: Duration = Duration::from_millis(5);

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

    /// A wake from a pacing wait keeps the credit of its lateness up to MAX_CATCH_UP and sends it with the bucket; the credit
    /// beyond that is counted as dropped and late. A wake before the deadline changes nothing; a sender that comes back late
    /// from the driver's yield keeps that time too; a gap in which the window was closed keeps nothing and is not counted
    /// late. The timer handled inside a burst (the driver yields every 20 datagrams and then handles the expired pacing
    /// timer) loses nothing; credit still carried when the window closes is given up and counted apart.
    #[test]
    fn keeps_the_credit_while_pacing_alone_holds_the_sender() {
        let (rtt, mtu, rate) = (Duration::from_millis(80), 1200u16, 12_500_000u64); // 100 Mbit/s: bucket 20,000 B = 1.6 ms
        let window = window_for_rate(rate, rtt);
        let ms = Duration::from_millis;
        // everything the pacer lets out at one instant, in packets of one MTU, the pacing timer handled after every 20 as the
        // driver does; then the deadline of the wait it ends in
        let send_all = |p: &mut Pacer, now: Instant| {
            let mut sent = 0u64;
            loop {
                match p.delay(rtt, mtu as u64, mtu, window, now) {
                    Some(deadline) => return (sent, deadline),
                    None => {
                        p.on_transmit(mtu);
                        sent += mtu as u64;
                        if sent / mtu as u64 % 20 == 0 {
                            p.wait_over();
                        }
                    }
                }
            }
        };
        let near = |a: u64, b: u64| a.abs_diff(b) <= 2 * mtu as u64; // whole packets, and the bucket's rest below one
        let t0 = Instant::now();
        let mut p = Pacer::new(rtt, window, mtu, t0);
        let bucket = p.capacity;
        let (_, deadline) = send_all(&mut p, t0);

        // 3 ms late: the bucket and the 3 ms go out, nothing is dropped
        let (sent, deadline) = send_all(&mut p, deadline + ms(3));
        assert!(near(sent, bucket + rate * 3 / 1000), "sent {sent}");
        assert_eq!((p.counters.discarded, p.counters.late_wakes, p.counters.late), (0, 1, ms(3)));

        // 12 ms late: the bucket and MAX_CATCH_UP go out, the other 7 ms are dropped and counted late
        let (sent, deadline) = send_all(&mut p, deadline + ms(12));
        assert!(near(sent, bucket + rate * 5 / 1000), "sent {sent}");
        let c = p.counters;
        assert!(near(c.discarded, rate * 7 / 1000), "dropped {}", c.discarded);
        assert_eq!((c.discarded_late, c.late_wakes, c.late), (c.discarded, 2, ms(15)));

        // woken before the deadline (an ACK): what has accrued goes out, nothing is kept, dropped or late
        let early = deadline - ms(1);
        let (sent, deadline) = send_all(&mut p, early);
        assert!(sent < bucket, "sent {sent}");
        assert_eq!((p.counters.discarded, p.counters.late_wakes, p.carried), (c.discarded, 2, 0));

        // on time, but the driver yields after 5 packets and polls again 2 ms later: pacing alone held the sender, the 2 ms
        // go out
        for _ in 0..5 {
            assert!(p.delay(rtt, mtu as u64, mtu, window, deadline).is_none());
            p.on_transmit(mtu);
        }
        p.wait_over();
        let (sent, deadline) = send_all(&mut p, deadline + ms(2));
        assert!(near(5 * mtu as u64 + sent, bucket + rate * 2 / 1000), "sent {sent}");
        assert_eq!((p.counters.discarded, p.counters.late_wakes), (c.discarded, 3));

        // the timer expired with the window closed, the pacer reached 10 ms later: one bucket, the rest dropped, not late
        p.wait_over();
        p.stop_catch_up();
        let (sent, deadline) = send_all(&mut p, deadline + ms(10));
        assert!(near(sent, bucket), "sent {sent}");
        assert!(near(p.counters.discarded - c.discarded, rate / 100), "dropped {}", p.counters.discarded - c.discarded);
        assert_eq!((p.counters.discarded_late, p.counters.late_wakes, p.counters.given_up), (c.discarded_late, 3, 0));

        // a late sender's credit not yet sent when the window closes is given up, counted as dropped and given up, not late
        let c = p.counters;
        assert!(p.delay(rtt, mtu as u64, mtu, window, deadline + ms(3)).is_none());
        let carried = p.carried;
        assert!(near(carried, rate * 3 / 1000), "carried {carried}");
        p.wait_over();
        assert_eq!(p.carried, carried);
        p.stop_catch_up();
        let (d, dl) = (p.counters.discarded - c.discarded, p.counters.discarded_late - c.discarded_late);
        assert_eq!((p.carried, d, dl, p.counters.given_up), (0, carried, 0, carried));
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
