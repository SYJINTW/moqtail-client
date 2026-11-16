use std::collections::VecDeque;
use std::fmt::{Debug, Display, Formatter};

use super::min_max::MinMax;
use crate::{Duration, Instant};

/// Packets remembered between send and ack; older ones are forgotten (their ack gives no sample).
const MAX_TRACKED_PACKETS: usize = 1 << 16;

/// What had been delivered when a packet was sent.
#[derive(Clone, Copy, Debug)]
struct SentMark {
    sent: Instant,
    total_acked: u64,
    acked_time: Option<Instant>,
    /// send time of the packet acked last when this one was sent
    first_sent_time: Instant,
    /// sent in an app-limited phase: its rate sample shows what the sender offered, not what the path carries
    app_limited: bool,
}

/// Delivery rate per packet (draft-cheng-iccrg-delivery-rate-estimation): bytes delivered between a packet's
/// send and its ack over that interval, kept in a windowed max over rounds (draft-cardwell-iccrg-bbr).
#[derive(Clone, Debug, Default)]
pub(crate) struct BandwidthEstimation {
    total_acked: u64,
    acked_time: Option<Instant>,
    first_sent_time: Option<Instant>,
    sent_marks: VecDeque<SentMark>,
    max_filter: MinMax,
    acked_at_last_window: u64,
    /// app-limited phase (draft-cheng-iccrg-delivery-rate-estimation 3.4, Chromium BandwidthSampler): it ends when a
    /// packet sent after `app_limited_end` (the last packet sent at the latest `on_app_limited`; None: none sent) is acked
    app_limited: bool,
    app_limited_end: Option<Instant>,
    last_sample_app_limited: bool,
}

impl BandwidthEstimation {
    pub(crate) fn on_app_limited(&mut self) {
        self.app_limited = true;
        self.app_limited_end = self.sent_marks.back().map(|m| m.sent);
    }

    /// whether the latest rate sample came from a packet sent in an app-limited phase
    pub(crate) fn last_sample_app_limited(&self) -> bool {
        self.last_sample_app_limited
    }

    pub(crate) fn on_sent(&mut self, now: Instant, _bytes: u64) {
        if self.sent_marks.len() == MAX_TRACKED_PACKETS {
            self.sent_marks.pop_front();
        }
        self.sent_marks.push_back(SentMark {
            sent: now,
            total_acked: self.total_acked,
            acked_time: self.acked_time,
            first_sent_time: *self.first_sent_time.get_or_insert(now),
            app_limited: self.app_limited,
        });
    }

    pub(crate) fn on_ack(
        &mut self,
        now: Instant,
        sent: Instant,
        bytes: u64,
        round: u64,
    ) {
        self.total_acked += bytes;
        self.acked_time = Some(now);
        if self.app_limited && self.app_limited_end.is_none_or(|end| sent > end) {
            self.app_limited = false;
        }

        while self.sent_marks.front().is_some_and(|m| m.sent < sent) {
            self.sent_marks.pop_front();
        }
        let Some(mark) = self.sent_marks.front().copied().filter(|m| m.sent == sent) else {
            return;
        };
        self.first_sent_time = Some(sent);
        // the longer of the send and the ack interval: acks bunched together cannot show a rate above what was sent
        let ack_elapsed = now.saturating_duration_since(mark.acked_time.unwrap_or(mark.sent));
        let send_elapsed = sent.saturating_duration_since(mark.first_sent_time);
        let Some(bandwidth) = Self::bw_from_delta(
            self.total_acked - mark.total_acked,
            ack_elapsed.max(send_elapsed),
        ) else {
            return;
        };
        self.last_sample_app_limited = mark.app_limited;
        if !mark.app_limited || bandwidth > self.max_filter.get() {
            self.max_filter.update_max(round, bandwidth);
        }
    }

    pub(crate) fn bytes_acked_this_window(&self) -> u64 {
        self.total_acked - self.acked_at_last_window
    }

    pub(crate) fn end_acks(&mut self) {
        self.acked_at_last_window = self.total_acked;
    }

    pub(crate) fn get_estimate(&self) -> u64 {
        self.max_filter.get()
    }

    pub(crate) const fn bw_from_delta(bytes: u64, delta: Duration) -> Option<u64> {
        let window_duration_ns = delta.as_nanos();
        if window_duration_ns == 0 {
            return None;
        }
        let b_ns = bytes * 1_000_000_000;
        let bytes_per_second = b_ns / (window_duration_ns as u64);
        Some(bytes_per_second)
    }
}

impl Display for BandwidthEstimation {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:.3} MB/s",
            self.get_estimate() as f32 / (1024 * 1024) as f32
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RTT: Duration = Duration::from_millis(20);
    const PACKET: u64 = 1200;

    /// A link of `rate` bytes/s fed at 1.2 x that rate with acks after one RTT plus queueing; one BBR round per RTT.
    fn run_link(est: &mut BandwidthEstimation, t0: Instant, rate: u64, rounds: u64, first_round: u64) -> Instant {
        let send_gap = Duration::from_nanos(PACKET * 1_000_000_000 / (rate * 6 / 5));
        let serve = Duration::from_nanos(PACKET * 1_000_000_000 / rate);
        let end = t0 + RTT * rounds as u32;
        let mut inflight: VecDeque<(Instant, Instant)> = VecDeque::new(); // (sent, ack time)
        let mut link_free = t0;
        let mut next_send = t0;
        let mut now = t0;
        while now < end {
            let next_ack = inflight.front().map(|&(_, a)| a);
            if next_ack.is_some_and(|a| a <= next_send) {
                let (sent, ack) = inflight.pop_front().unwrap();
                now = ack;
                let round = first_round + (ack - t0).as_nanos() as u64 / RTT.as_nanos() as u64;
                est.on_ack(ack, sent, PACKET, round);
            } else {
                now = next_send;
                est.on_sent(now, PACKET);
                link_free = link_free.max(now) + serve;
                inflight.push_back((now, link_free + RTT));
                next_send += send_gap;
            }
        }
        end
    }

    fn within(value: u64, target: u64, tolerance: f64) -> bool {
        (value as f64 - target as f64).abs() <= tolerance * target as f64
    }

    #[test]
    fn estimate_falls_after_the_link_slows() {
        let mut est = BandwidthEstimation::default();
        let (fast, slow) = (12_500_000, 3_750_000); // 100 and 30 Mbit/s
        let t = run_link(&mut est, Instant::now(), fast, 30, 0);
        assert!(within(est.get_estimate(), fast, 0.15), "fast: {}", est.get_estimate());
        run_link(&mut est, t, slow, 40, 30);
        assert!(within(est.get_estimate(), slow, 0.25), "slow: {}", est.get_estimate());
    }

    #[test]
    fn bunched_acks_do_not_inflate_the_estimate() {
        let rate = 12_500_000u64;
        let mut est = BandwidthEstimation::default();
        let t0 = Instant::now();
        // Packets leave in bursts of 10 back to back, on average at the link rate; acks arrive only on 10 ms ticks.
        let burst_gap = Duration::from_nanos(10 * PACKET * 1_000_000_000 / rate);
        let tick = Duration::from_millis(10);
        let mut events: Vec<(Instant, Instant)> = Vec::new();
        let mut t = t0;
        while t < t0 + Duration::from_secs(2) {
            for i in 0..10 {
                let sent = t + Duration::from_micros(i);
                let arrive = sent + RTT;
                let ticks = (arrive - t0).as_nanos().div_ceil(tick.as_nanos()) as u32;
                events.push((sent, t0 + tick * ticks));
            }
            t += burst_gap;
        }
        let mut by_sent = events.clone();
        by_sent.sort();
        let mut sent_iter = by_sent.iter().peekable();
        let mut acks = events;
        acks.sort_by_key(|&(sent, ack)| (ack, sent));
        let mut max_seen = 0;
        for &(sent, ack) in &acks {
            while let Some(&&(s, _)) = sent_iter.peek() {
                if s > ack {
                    break;
                }
                est.on_sent(s, PACKET);
                sent_iter.next();
            }
            let round = (ack - t0).as_nanos() as u64 / RTT.as_nanos() as u64;
            est.on_ack(ack, sent, PACKET, round);
            max_seen = max_seen.max(est.get_estimate());
        }
        assert!(max_seen as f64 <= rate as f64 * 1.25, "estimate {} above 1.25 x {}", max_seen, rate);
        assert!(within(est.get_estimate(), rate, 0.25), "estimate {}", est.get_estimate());
    }

    #[test]
    fn acks_arriving_together_cannot_show_a_rate_above_the_send_rate() {
        let mut est = BandwidthEstimation::default();
        let t0 = Instant::now();
        let at = |us: u64| t0 + Duration::from_micros(us);
        est.on_sent(at(0), PACKET);
        let early: Vec<Instant> = (0..20).map(|i| at(5_000 + 50 * i)).collect();
        for &s in &early {
            est.on_sent(s, PACKET);
        }
        est.on_ack(at(19_800), at(0), PACKET, 0);
        est.on_sent(at(19_900), PACKET); // sent right after an ack ...
        let before = est.get_estimate();
        for (i, &s) in early.iter().enumerate() {
            est.on_ack(at(20_000 + i as u64), s, PACKET, 1); // ... acked in a bunch with 20 older packets
        }
        est.on_ack(at(20_020), at(19_900), PACKET, 1);
        // 25 kB over 0.2 ms would be 110 MB/s; the packets left 20 ms apart: about 1.3 MB/s
        assert!(est.get_estimate() <= before.max(3_000_000), "estimate {}", est.get_estimate());
    }

    #[test]
    fn samples_of_an_idle_sender_never_replace_the_estimate() {
        // A sender that runs out of data between packets (a reused server waiting for its next viewer): its slow samples
        // are app-limited per packet, so they cannot replace the estimate even after the max filter's window has passed.
        let mut est = BandwidthEstimation::default();
        let t0 = Instant::now();
        let t = run_link(&mut est, t0, 12_500_000, 30, 0) + RTT; // after the link's last packet
        let before = est.get_estimate();
        for i in 0..40u64 {
            est.on_app_limited();
            let sent = t + Duration::from_millis(100 * i);
            est.on_sent(sent, PACKET);
            est.on_ack(sent + RTT, sent, PACKET, 30 + 5 * i);
            assert!(est.last_sample_app_limited());
        }
        assert_eq!(est.get_estimate(), before);
    }

    #[test]
    fn the_app_limited_phase_ends_with_the_ack_of_a_packet_sent_in_it() {
        let mut est = BandwidthEstimation::default();
        let t0 = Instant::now();
        let at = |ms: u64| t0 + Duration::from_millis(ms);
        est.on_sent(at(0), PACKET);
        est.on_app_limited(); // phase ends once a packet sent after at(0) is acked
        est.on_sent(at(1), PACKET);
        est.on_ack(at(20), at(0), PACKET, 0);
        est.on_sent(at(21), PACKET); // still in the phase: at(1) not yet acked
        est.on_ack(at(21), at(1), PACKET, 1);
        assert!(est.last_sample_app_limited());
        est.on_sent(at(22), PACKET); // phase over
        est.on_ack(at(41), at(21), PACKET, 2);
        assert!(est.last_sample_app_limited());
        est.on_ack(at(42), at(22), PACKET, 2);
        assert!(!est.last_sample_app_limited());
    }
}
