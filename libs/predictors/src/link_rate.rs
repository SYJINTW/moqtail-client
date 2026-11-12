//! The relay's QUIC rate toward one viewer, as published on the track `rate/<sid>` (relay `rate_track.rs`, read by
//! `origin-edge -c edge`): one 32-byte object per sample, little endian.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkRate {
  /// seconds since the relay started the track
  pub t_s: f64,
  /// the rate the connection's congestion controller sends at, bytes/s: the oracle's rate, or for BBR the window over the smoothed RTT
  pub bytes_per_s: f64,
  /// smoothed round-trip time, seconds
  pub rtt_s: f64,
  /// congestion window, bytes
  pub cwnd: u64,
}

impl LinkRate {
  pub const BYTES: usize = 32;

  pub fn encode(&self) -> [u8; Self::BYTES] {
    let mut b = [0u8; Self::BYTES];
    b[0..8].copy_from_slice(&self.t_s.to_le_bytes());
    b[8..16].copy_from_slice(&self.bytes_per_s.to_le_bytes());
    b[16..24].copy_from_slice(&self.rtt_s.to_le_bytes());
    b[24..32].copy_from_slice(&self.cwnd.to_le_bytes());
    b
  }

  pub fn decode(b: &[u8]) -> Option<Self> {
    if b.len() != Self::BYTES {
      return None;
    }
    let f = |i: usize| f64::from_le_bytes(b[i..i + 8].try_into().unwrap());
    Some(Self { t_s: f(0), bytes_per_s: f(8), rtt_s: f(16), cwnd: u64::from_le_bytes(b[24..32].try_into().unwrap()) })
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn round_trip() {
    let s = LinkRate { t_s: 1.5, bytes_per_s: 12.5e6, rtt_s: 0.031, cwnd: 123_456 };
    assert_eq!(LinkRate::decode(&s.encode()), Some(s));
  }

  #[test]
  fn wrong_length_is_refused() {
    assert_eq!(LinkRate::decode(&[0u8; 31]), None);
  }
}
