//! Client bandwidth estimate from the bytes it receives, one sample per `SAMPLE_S`.
//! - `Harmonic`: harmonic mean of the last `HISTORY` samples (0.5 s), the estimate for the next 1 s (L3GS §3.4; MPC,
//!   Yin et al., SIGCOMM 2015).
//! - `Ewma`: exponentially weighted moving average, weight `EWMA_WEIGHT` on the newest sample (LTS, MMSys'25).
//!
//! An interval with no bytes is no sample: a zero would make the harmonic mean 0 for the whole window. The interval in
//! which the first bytes arrive is dropped too (data started inside it, so it under-reads the link).

use std::collections::VecDeque;

/// Sample period, seconds.
pub const SAMPLE_S: f64 = 0.1;
/// Samples in the harmonic mean: 0.5 s of history.
pub const HISTORY: usize = 5;
/// EWMA weight of the newest sample (LTS).
pub const EWMA_WEIGHT: f64 = 0.2;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
  Harmonic,
  Ewma,
}

#[derive(Debug, Clone)]
pub struct BandwidthEstimator {
  kind: Kind,
  samples: VecDeque<f64>,
  ewma: Option<f64>,
  started: bool,
}

impl BandwidthEstimator {
  pub fn new(kind: Kind) -> Self {
    Self { kind, samples: VecDeque::with_capacity(HISTORY), ewma: None, started: false }
  }

  /// One sample: `bytes` received over the last `dt_s` seconds. Returns the estimate (bytes/s) for the next second.
  pub fn push(&mut self, bytes: u64, dt_s: f64) -> Option<f64> {
    if bytes > 0 && !self.started {
      self.started = true; // partial interval: data began inside it
    } else if bytes > 0 && dt_s > 0.0 {
      let r = bytes as f64 / dt_s;
      if self.samples.len() == HISTORY {
        self.samples.pop_front();
      }
      self.samples.push_back(r);
      self.ewma = Some(match self.ewma {
        Some(e) => EWMA_WEIGHT * r + (1.0 - EWMA_WEIGHT) * e,
        None => r,
      });
    }
    self.estimate()
  }

  /// Bytes/s expected over the next second; None before the first bytes.
  pub fn estimate(&self) -> Option<f64> {
    match self.kind {
      Kind::Ewma => self.ewma,
      Kind::Harmonic if self.samples.is_empty() => None,
      Kind::Harmonic => Some(self.samples.len() as f64 / self.samples.iter().map(|r| 1.0 / r).sum::<f64>()),
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn no_estimate_before_data_and_idle_intervals_skipped() {
    let mut e = BandwidthEstimator::new(Kind::Harmonic);
    assert_eq!(e.push(0, 0.1), None);
    assert_eq!(e.push(10, 0.1), None); // first interval with data: partial, dropped
    assert_eq!(e.push(1000, 0.1), Some(10_000.0));
    assert_eq!(e.push(0, 0.1), Some(10_000.0)); // idle: no sample
  }

  #[test]
  fn harmonic_mean_of_last_five() {
    let mut e = BandwidthEstimator::new(Kind::Harmonic);
    for b in [7u64, 100_000, 1, 1, 1, 1, 1] {
      e.push(b, 0.1); // the 100 kB sample falls out of the 0.5 s window
    }
    assert!((e.estimate().unwrap() - 10.0).abs() < 1e-9);
    let mut e = BandwidthEstimator::new(Kind::Harmonic);
    for b in [7u64, 1000, 1000, 1000, 1000, 4000] {
      e.push(b, 0.1);
    }
    // 5 / (4/10000 + 1/40000) = 11764.7: a burst moves the harmonic mean little, a dip a lot
    assert!((e.estimate().unwrap() - 5.0 / (4.0 / 10_000.0 + 1.0 / 40_000.0)).abs() < 1e-6);
    let mut e = BandwidthEstimator::new(Kind::Harmonic);
    for b in [7u64, 4000, 4000, 4000, 4000, 1000] {
      e.push(b, 0.1);
    }
    assert!((e.estimate().unwrap() - 5.0 / (4.0 / 40_000.0 + 1.0 / 10_000.0)).abs() < 1e-6); // 25000
  }

  #[test]
  fn ewma_weights_newest_by_0_2() {
    let mut e = BandwidthEstimator::new(Kind::Ewma);
    e.push(7, 0.1); // partial, dropped
    e.push(1000, 0.1); // first sample sets it: 10000
    e.push(2000, 0.1); // 0.2 x 20000 + 0.8 x 10000
    assert!((e.estimate().unwrap() - 12_000.0).abs() < 1e-9);
  }

  #[test]
  fn steady_link_estimates_the_link() {
    // 100 Mbit/s = 12.5 MB/s, samples of 1.25 MB per 100 ms with +-10 % jitter
    for kind in [Kind::Harmonic, Kind::Ewma] {
      let mut e = BandwidthEstimator::new(kind);
      for i in 0..50 {
        e.push(if i % 2 == 0 { 1_375_000 } else { 1_125_000 }, 0.1);
      }
      let est = e.estimate().unwrap();
      assert!((est / 12.5e6 - 1.0).abs() < 0.04, "{kind:?}: {est}"); // harmonic mean: 3 % under the mean
    }
  }
}
