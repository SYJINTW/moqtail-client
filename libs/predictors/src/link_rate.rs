//! The relay's QUIC rate toward one viewer, as published on the track `rate/<sid>` (relay `rate_track.rs`, read by
//! `origin-edge -c edge`): one 40-byte object per sample, little endian.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkRate {
  /// seconds since the relay started the track
  pub t_s: f64,
  /// the rate in bytes/s, from `source`
  pub bytes_per_s: f64,
  /// smoothed round-trip time, seconds
  pub rtt_s: f64,
  /// congestion window, bytes
  pub cwnd: u64,
  pub source: RateSource,
}

/// Where `LinkRate::bytes_per_s` comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RateSource {
  /// the oracle controller's configured rate (full knowledge)
  Oracle = 0,
  /// BBR's own bandwidth estimate (windowed max of its delivery rate), over samples taken while the sender was not application-limited
  BbrDeliveryRate = 1,
}

impl RateSource {
  fn from_u64(v: u64) -> Option<Self> {
    match v {
      0 => Some(Self::Oracle),
      1 => Some(Self::BbrDeliveryRate),
      _ => None,
    }
  }
}

/// RFC 9002 section 6.2.2 kInitialRtt, also quinn's default `TransportConfig::initial_rtt`: the RTT a connection assumes before it has data.
pub const QUIC_INITIAL_RTT_S: f64 = 0.333;

/// The rate a connection starts at, bytes/s: its congestion controller's initial window over the initial RTT (the pacing
/// rate BBR itself starts with, `quinn-proto` `congestion/bbr`, before its RTT estimate has a sample from data).
pub fn initial_bytes_per_s(initial_window: u64) -> f64 {
  initial_window as f64 / QUIC_INITIAL_RTT_S
}

impl LinkRate {
  pub const BYTES: usize = 40;
  /// Columns of `csv`, after the receiver's own clock column (edge `link_rate_<sid>.csv`, client `link_rate.csv`).
  pub const CSV_COLUMNS: &'static str = "t_relay_s,bytes_per_s,rtt_s,cwnd,source";

  pub fn csv(&self) -> String {
    format!("{:.4},{:.0},{:.5},{},{:?}", self.t_s, self.bytes_per_s, self.rtt_s, self.cwnd, self.source)
  }

  pub fn encode(&self) -> [u8; Self::BYTES] {
    let mut b = [0u8; Self::BYTES];
    b[0..8].copy_from_slice(&self.t_s.to_le_bytes());
    b[8..16].copy_from_slice(&self.bytes_per_s.to_le_bytes());
    b[16..24].copy_from_slice(&self.rtt_s.to_le_bytes());
    b[24..32].copy_from_slice(&self.cwnd.to_le_bytes());
    b[32..40].copy_from_slice(&(self.source as u64).to_le_bytes());
    b
  }

  pub fn decode(b: &[u8]) -> Option<Self> {
    if b.len() != Self::BYTES {
      return None;
    }
    let f = |i: usize| f64::from_le_bytes(b[i..i + 8].try_into().unwrap());
    let u = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
    Some(Self { t_s: f(0), bytes_per_s: f(8), rtt_s: f(16), cwnd: u(24), source: RateSource::from_u64(u(32))? })
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn round_trip() {
    let s = LinkRate { t_s: 1.5, bytes_per_s: 12.5e6, rtt_s: 0.031, cwnd: 123_456, source: RateSource::BbrDeliveryRate };
    assert_eq!(LinkRate::decode(&s.encode()), Some(s));
  }

  #[test]
  fn initial_rate_is_the_window_over_the_initial_rtt() {
    assert!((initial_bytes_per_s(240_000) - 240_000.0 / 0.333).abs() < 1e-6);
  }

  #[test]
  fn wrong_length_is_refused() {
    assert_eq!(LinkRate::decode(&[0u8; 31]), None);
  }
}
