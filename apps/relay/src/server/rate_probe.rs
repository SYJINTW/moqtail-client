//! The rate an oracle congestion controller sends at, for `rate_track.rs` to publish. A BBR connection has no probe
//! value (0): its rate is read from the connection's window and RTT instead (`rate_track.rs`).
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

#[derive(Default)]
pub struct RateProbe(AtomicU64);

impl RateProbe {
  /// bytes/s the controller sends at, 0 = it publishes none
  pub fn bytes_per_s(&self) -> u64 {
    self.0.load(Ordering::Relaxed)
  }

  pub fn set(&self, bytes_per_s: u64) {
    self.0.store(bytes_per_s, Ordering::Relaxed);
  }
}

/// Probes of the open raw-QUIC connections, by the connection's stable id.
fn probes() -> &'static Mutex<HashMap<usize, Arc<RateProbe>>> {
  static PROBES: OnceLock<Mutex<HashMap<usize, Arc<RateProbe>>>> = OnceLock::new();
  PROBES.get_or_init(Default::default)
}

pub fn register(stable_id: usize, probe: Arc<RateProbe>) {
  probes().lock().unwrap().insert(stable_id, probe);
}

pub fn get(stable_id: usize) -> Option<Arc<RateProbe>> {
  probes().lock().unwrap().get(&stable_id).cloned()
}

pub fn unregister(stable_id: usize) {
  probes().lock().unwrap().remove(&stable_id);
}
