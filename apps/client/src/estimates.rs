//! Client bandwidth estimate it reports and the pose it ranks tiles at (algorithms: `libs/predictors`).

use crate::nerf_trace::NeRfFrameJson;
use anyhow::Result;
use bytes::Bytes;
use moqtail::transport::connection::TransportConnection;
use predictors::bandwidth::{BandwidthEstimator, Kind, SAMPLE_S};
use predictors::viewport::{C2w, ErrorLog, PosePredictor};
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Datagram to the relay every sample: this magic, then the estimate in bytes/s (f64, little endian). 'G' (0x47)
/// cannot start a MoQ object datagram: its type is a one-byte varint <= 0x3f.
pub const BW_DATAGRAM_MAGIC: &[u8; 4] = b"GSBW";

/// Every `SAMPLE_S`: the bytes `received` since the last sample go into the estimator; the estimate goes to the relay
/// and into the returned cell (f64 bits, bytes/s; 0 = none yet). Logged to `<out_dir>/bw_estimate.csv`.
pub fn spawn_bandwidth_reporter(
  conn: Arc<TransportConnection>, received: Arc<AtomicU64>, kind: Kind, out_dir: &str, t0: Instant,
) -> Result<Arc<AtomicU64>> {
  let mut log = std::fs::File::create(format!("{out_dir}/bw_estimate.csv"))?;
  writeln!(log, "t_s,bytes,sample_mbps,estimate_mbps")?;
  let cell = Arc::new(AtomicU64::new(0f64.to_bits()));
  let out = cell.clone();
  tokio::spawn(async move {
    let mut est = BandwidthEstimator::new(kind);
    let mut tick = tokio::time::interval(Duration::from_secs_f64(SAMPLE_S));
    let (mut last_t, mut last_b) = (Instant::now(), received.load(Ordering::Relaxed));
    loop {
      tick.tick().await;
      let (now, b) = (Instant::now(), received.load(Ordering::Relaxed));
      let dt = now.duration_since(last_t).as_secs_f64();
      let e = est.push(b - last_b, dt);
      if let Some(e) = e {
        cell.store(e.to_bits(), Ordering::Relaxed);
        let mut d = Vec::with_capacity(12);
        d.extend_from_slice(BW_DATAGRAM_MAGIC);
        d.extend_from_slice(&e.to_le_bytes());
        let _ = conn.send_datagram(Bytes::from(d)); // lost or refused: the next one follows
      }
      let _ = writeln!(
        log,
        "{:.4},{},{:.3},{}",
        t0.elapsed().as_secs_f64(),
        b - last_b,
        (b - last_b) as f64 * 8.0 / dt / 1e6,
        e.map(|e| format!("{:.3}", e * 8.0 / 1e6)).unwrap_or_default()
      );
      (last_t, last_b) = (now, b);
    }
  });
  Ok(out)
}

/// The pose to rank tiles at: the trace pose of the current frame (`horizon_s` = 0), or the viewport predictor's pose
/// `horizon_s` ahead from the frames seen so far. Predictions are scored in `<out_dir>/pose_error.csv`.
pub struct PoseSource {
  horizon_s: f64,
  pred: PosePredictor,
  err: ErrorLog,
  next: usize,
  log: Option<std::fs::File>,
}

impl PoseSource {
  pub fn new(horizon_s: f64, out_dir: &str) -> Result<Self> {
    let log = if horizon_s > 0.0 {
      let mut f = std::fs::File::create(format!("{out_dir}/pose_error.csv"))?;
      writeln!(f, "t_made,t_target,t_true,pos_err,ang_err_deg")?;
      Some(f)
    } else {
      None
    };
    Ok(Self { horizon_s, pred: PosePredictor::new(), err: ErrorLog::new(), next: 0, log })
  }

  pub fn predicting(&self) -> bool {
    self.horizon_s > 0.0
  }

  /// Pose to rank at when `frame` (trace frame i is at i / fps s) is the current one.
  pub fn at(&mut self, frames: &[NeRfFrameJson], fps: u32, frame: usize) -> Result<C2w> {
    let now = &frames[frame].transform_matrix;
    if self.horizon_s <= 0.0 {
      return Ok(*now);
    }
    while self.next <= frame {
      let (t, c) = (self.next as f64 / fps as f64, &frames[self.next].transform_matrix);
      self.pred.push(t, c);
      for r in self.err.observe(t, c) {
        if let Some(f) = &mut self.log {
          writeln!(f, "{:.4},{:.4},{:.4},{:.5},{:.4}", r.t_made, r.t_target, r.t_true, r.pos_err, r.ang_err_deg)?;
        }
      }
      self.next += 1;
    }
    let t = frame as f64 / fps as f64;
    let p = self.pred.predict(t + self.horizon_s).unwrap_or(*now);
    self.err.predicted(t, t + self.horizon_s, p);
    Ok(p)
  }
}
