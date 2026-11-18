//! Client bandwidth estimate it reports and the pose it ranks tiles at (algorithms: `libs/predictors`).

use crate::nerf_trace::NeRfFrameJson;
use anyhow::Result;
use predictors::bandwidth::{BandwidthEstimator, Kind, SAMPLE_S};
use predictors::viewport::{C2w, ErrorLog, PosePredictor};
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Every `SAMPLE_S`: the bytes `received` since the last sample go into the estimator; the estimate goes into the returned cell (f64 bits, bytes/s; 0 = none yet). Logged to `<out_dir>/bw_estimate.csv`.
pub fn spawn_bandwidth_reporter(
  received: Arc<AtomicU64>, kind: Kind, out_dir: &str, t0: Instant,
) -> Result<Arc<AtomicU64>> {
  let mut log = moqtail::log::LogFile::create(format!("{out_dir}/bw_estimate.csv"))?;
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

/// The pose to rank tiles at: the trace pose of the current frame (`base_s` = 0), or the viewport predictor's pose
/// `base_s` + the connection's smoothed RTT ahead (the time the data this decision requests needs to arrive) from the frames
/// seen so far. Predictions are scored in `<out_dir>/pose_error.csv`, the horizon used per tick is in `<out_dir>/predict_horizon.csv`.
pub struct PoseSource {
  base_s: f64,
  pred: PosePredictor,
  err: ErrorLog,
  next: usize,
  log: Option<moqtail::log::LogFile>,
  horizon_log: Option<moqtail::log::LogFile>,
}

impl PoseSource {
  pub fn new(base_s: f64, out_dir: &str) -> Result<Self> {
    let horizon_log = if base_s > 0.0 {
      let mut f = moqtail::log::LogFile::create(format!("{out_dir}/predict_horizon.csv"))?;
      writeln!(f, "t_s,base_s,rtt_s,horizon_s")?;
      Some(f)
    } else {
      None
    };
    let log = if base_s > 0.0 {
      let mut f = moqtail::log::LogFile::create(format!("{out_dir}/pose_error.csv"))?;
      writeln!(f, "t_made,t_target,t_true,pos_err,ang_err_deg")?;
      Some(f)
    } else {
      None
    };
    Ok(Self { base_s, pred: PosePredictor::new(), err: ErrorLog::new(), next: 0, log, horizon_log })
  }

  pub fn predicting(&self) -> bool {
    self.base_s > 0.0
  }

  /// Pose to rank at when `frame` (trace frame i is at i / fps s) is the current one; `rtt_s` = the connection's smoothed RTT now.
  pub fn at(&mut self, frames: &[NeRfFrameJson], fps: u32, frame: usize, rtt_s: f64) -> Result<C2w> {
    let now = &frames[frame].transform_matrix;
    if self.base_s <= 0.0 {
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
    let horizon = self.base_s + rtt_s;
    if let Some(f) = &mut self.horizon_log {
      writeln!(f, "{:.4},{:.4},{:.5},{:.5}", t, self.base_s, rtt_s, horizon)?;
    }
    let p = self.pred.predict(t + horizon).unwrap_or(*now);
    self.err.predicted(t, t + horizon, p);
    Ok(p)
  }
}

/// The poses the buffer values tiles at: the current trace pose and the viewport predictor's poses ¼, ½, ¾ and 1 x
/// `horizon_s` ahead, from the frames seen so far; `true_future` (`--buffer-true-future-poses`, the buffer's perfect-prediction
/// runs): the camera path's own frames at those times instead.
pub struct FuturePoses {
  horizon_s: f64,
  true_future: bool,
  pred: PosePredictor,
  next: usize,
}

impl FuturePoses {
  pub fn new(horizon_s: f64, true_future: bool) -> Self {
    Self { horizon_s, true_future, pred: PosePredictor::new(), next: 0 }
  }

  pub fn at(&mut self, frames: &[NeRfFrameJson], fps: u32, frame: usize) -> Vec<C2w> {
    if self.true_future {
      return (0..=4).map(|k| frames[(frame + (self.horizon_s * k as f64 / 4.0 * fps as f64).round() as usize).min(frames.len() - 1)].transform_matrix).collect();
    }
    while self.next <= frame {
      self.pred.push(self.next as f64 / fps as f64, &frames[self.next].transform_matrix);
      self.next += 1;
    }
    let (now, t) = (frames[frame].transform_matrix, frame as f64 / fps as f64);
    let mut poses = vec![now];
    for k in 1..=4 {
      poses.push(self.pred.predict(t + self.horizon_s * k as f64 / 4.0).unwrap_or(now));
    }
    poses
  }
}

#[cfg(test)]
mod tests {
  use super::{FuturePoses, NeRfFrameJson, PoseSource};

  /// An accelerating camera (x = frame²): the predictor extrapolates linearly, the true poses are the path's own frames, the
  /// last frame repeats past the end.
  #[test]
  fn true_future_poses_are_the_paths_own_frames() {
    let frames: Vec<NeRfFrameJson> = (0..12)
      .map(|i| serde_json::from_value(serde_json::json!({"file_path":"f","transform_matrix":[[1.0,0.0,0.0,(i * i) as f64],[0.0,1.0,0.0,0.0],[0.0,0.0,1.0,0.0],[0.0,0.0,0.0,1.0]]})).unwrap())
      .collect();
    let xs = |p: Vec<predictors::viewport::C2w>| p.iter().map(|m| m[0][3]).collect::<Vec<_>>();
    // fps 8, horizon 1 s: +2, +4, +6, +8 frames
    assert_eq!(xs(FuturePoses::new(1.0, true).at(&frames, 8, 2)), vec![4.0, 16.0, 36.0, 64.0, 100.0]);
    assert_eq!(xs(FuturePoses::new(1.0, true).at(&frames, 8, 9)), vec![81.0, 121.0, 121.0, 121.0, 121.0]);
    let mut pred = FuturePoses::new(1.0, false);
    let predicted = xs(pred.at(&frames, 8, 2));
    assert_eq!(predicted[0], 4.0);
    assert!(predicted[4] != 100.0, "linear extrapolation of x = frame²: {predicted:?}");
  }

  #[test]
  fn horizon_is_base_plus_rtt_and_logged() {
    let d = std::env::temp_dir().join(format!("pose_src_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let frame = |x: f64| -> predictors::viewport::C2w { [[1.0, 0.0, 0.0, x as f32], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]] };
    let frames: Vec<NeRfFrameJson> = (0..10).map(|i| serde_json::from_value(serde_json::json!({"file_path":"f","transform_matrix":frame(i as f64)})).unwrap()).collect();
    let mut src = PoseSource::new(0.1, d.to_str().unwrap()).unwrap();
    assert!(src.predicting());
    for f in 0..10 {
      src.at(&frames, 10, f, 0.2).unwrap();
    }
    drop(src); // its log is written by a thread of its own: complete once dropped
    let log = std::fs::read_to_string(d.join("predict_horizon.csv")).unwrap();
    assert_eq!(log.lines().next().unwrap(), "t_s,base_s,rtt_s,horizon_s");
    assert!(log.lines().last().unwrap().ends_with("0.1000,0.20000,0.30000"), "{log}");
    std::fs::remove_dir_all(&d).unwrap();
  }
}
