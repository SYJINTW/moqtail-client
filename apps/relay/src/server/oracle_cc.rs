//! Full-knowledge congestion controller (`--cc oracle`): QUIC sends at the link rate it is told, a fixed rate or a
//! trace, instead of estimating it. The window is the rate times the base RTT plus `QUEUE`, so the sender fills the
//! link but keeps only that much queued in the network; the stream priority order is decided in the send buffer.
use quinn_proto::RttEstimator;
use std::any::Any;
use std::sync::Arc;
use std::time::{Duration, Instant};
use wtransport::quinn::congestion::{Controller, ControllerFactory};

/// Queue the sender may keep in the network on top of the base RTT.
const QUEUE: Duration = Duration::from_millis(20);
const MIN_WINDOW_PACKETS: u64 = 10;

/// Link rate in Mbit/s over the time since the connection started: constant, or the steps of a trace (time_s,rate_mbps).
#[derive(Clone, Debug)]
pub enum Rate {
  Fixed(f64),
  Trace(Arc<Vec<(f64, f64)>>),
}

impl Rate {
  pub fn from_trace_file(path: &str) -> anyhow::Result<Self> {
    let text = std::fs::read_to_string(path)?;
    let steps = text
      .lines()
      .skip(1)
      .filter_map(|l| {
        let mut f = l.split(',').map(str::trim);
        Some((f.next()?.parse().ok()?, f.next()?.parse().ok()?))
      })
      .collect::<Vec<(f64, f64)>>();
    anyhow::ensure!(!steps.is_empty(), "no rows in oracle trace {path}");
    Ok(Self::Trace(Arc::new(steps)))
  }

  fn mbps_at(&self, t_s: f64) -> f64 {
    match self {
      Self::Fixed(r) => *r,
      Self::Trace(steps) => steps.iter().rev().find(|(t, _)| *t <= t_s).unwrap_or(&steps[0]).1,
    }
  }
}

/// Connections built so far, over all of the relay's ports.
static BUILT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Builds oracle controllers for connections after the first `bbr_first` (publisher, guard, ...), which get BBR.
pub struct OracleFactory {
  pub rate: Rate,
  pub bbr_first: u64,
}

impl ControllerFactory for OracleFactory {
  fn build(self: Arc<Self>, now: Instant, current_mtu: u16) -> Box<dyn Controller> {
    let nth = BUILT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if nth < self.bbr_first {
      return Arc::new(wtransport::quinn::congestion::BbrConfig::default()).build(now, current_mtu);
    }
    Box::new(Oracle { rate: self.rate.clone(), start: now, now, min_rtt: Duration::from_millis(1), mtu: current_mtu as u64 })
  }
}

#[derive(Clone)]
struct Oracle {
  rate: Rate,
  start: Instant,
  now: Instant,
  min_rtt: Duration,
  mtu: u64,
}

impl Oracle {
  fn window_bytes(&self) -> u64 {
    let bytes_per_s = self.rate.mbps_at(self.now.saturating_duration_since(self.start).as_secs_f64()) * 1e6 / 8.0;
    ((bytes_per_s * (self.min_rtt + QUEUE).as_secs_f64()) as u64).max(MIN_WINDOW_PACKETS * self.mtu)
  }
}

impl Controller for Oracle {
  fn on_sent(&mut self, now: Instant, _bytes: u64, _last_packet_number: u64) {
    self.now = now;
  }

  fn on_ack(&mut self, now: Instant, _sent: Instant, _bytes: u64, _app_limited: bool, rtt: &RttEstimator) {
    self.now = now;
    self.min_rtt = rtt.min().max(Duration::from_micros(100));
  }

  fn on_congestion_event(&mut self, now: Instant, _sent: Instant, _is_persistent_congestion: bool, _lost_bytes: u64) {
    self.now = now;
  }

  fn on_mtu_update(&mut self, new_mtu: u16) {
    self.mtu = new_mtu as u64;
  }

  fn window(&self) -> u64 {
    self.window_bytes()
  }

  fn clone_box(&self) -> Box<dyn Controller> {
    Box::new(self.clone())
  }

  fn initial_window(&self) -> u64 {
    self.window_bytes()
  }

  fn into_any(self: Box<Self>) -> Box<dyn Any> {
    self
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn trace_with_extra_columns_reads_time_and_rate() {
    let path = std::env::temp_dir().join(format!("oracle_trace_{}.csv", std::process::id()));
    std::fs::write(&path, "time_s,rate_mbps,loss_pct,delay_ms\n0,6.5,0.0,80.0\n1,30,0.0,80.0\n").unwrap();
    let rate = Rate::from_trace_file(path.to_str().unwrap()).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(rate.mbps_at(0.5), 6.5);
    assert_eq!(rate.mbps_at(1.5), 30.0);
  }
}
