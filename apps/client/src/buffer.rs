//! The client buffer of both client commands (`--buffer-mb`, off by default): `gsmoq_rank::buffer::Buffer` decides (what is
//! held, the victim, admission; its header has the policies), this wrapper turns the trace frame into a pose and writes the logs.
//!
//! Logs: `<out>/buffer.csv` per tick (column `evict_ms`: ms this tick spent on the quality scoring and the eviction, without the lock wait; column `dropped_gaussians`: Gaussians that arrived since the previous tick and were
//! dropped; server-ranked: the dropped rows themselves are in `dropped.bin`), `<out>/evictions.csv` per evicted track; arrivals.csv gets a `kept` column
//! (0 = dropped). GS-MOQT `edge/eval_scene.py` replays both to score what the client held at each time.


use crate::nerf_trace::NeRfDatasetJson;
use crate::tile_model::VisBox;
use anyhow::{Context, Result};
use gsmoq_rank::buffer::Buffer;
pub use gsmoq_rank::buffer::{Policy, Unit};
pub use gsmoq_rank::tile_model::QualityScore; // `--buffer-quality-score`; the tile quality model scores over the poses with it
use predictors::viewport::C2w;
use std::io::Write;
use tracing::warn;

pub struct ClientBuffer {
  core: Buffer,
  row_bytes: u64,
  /// seconds the caller spent computing this tick's `q_future` (`set_score_s`), logged with the tick's own time as `evict_ms`
  score_s: f64,
  warned: bool,
  log: Option<(std::io::BufWriter<moqtail::log::LogFile>, std::io::BufWriter<moqtail::log::LogFile>)>,
}

impl std::ops::Deref for ClientBuffer {
  type Target = Buffer;
  fn deref(&self) -> &Buffer {
    &self.core
  }
}

impl std::ops::DerefMut for ClientBuffer {
  fn deref_mut(&mut self) -> &mut Buffer {
    &mut self.core
  }
}

impl ClientBuffer {
  /// `limit` in Gaussians; tile boxes (`tile_min_corners`, `tile_max_corners`) from the dataset catalog; `size` = render
  /// width x height; `out_dir`: where buffer.csv and evictions.csv go (None = no logs).
  pub fn new(catalog: &serde_json::Value, limit: u64, policy: Policy, score: QualityScore, horizon_s: f64, size: (u32, u32), out_dir: Option<&str>, vb: VisBox) -> Result<Self> {
    let core = Buffer::new(catalog, limit, policy, score, horizon_s, size, vb)?;
    let log = match out_dir {
      Some(d) => {
        let mut b = std::io::BufWriter::new(moqtail::log::LogFile::create(format!("{d}/buffer.csv"))?);
        writeln!(b, "t_s,held_gaussians,held_mb,limit_gaussians,over_limit_gaussians,evicted_tracks,evicted_gaussians,rerequests,dropped_gaussians,evict_ms,evicted_objects")?;
        let mut e = std::io::BufWriter::new(moqtail::log::LogFile::create(format!("{d}/evictions.csv"))?);
        writeln!(e, "t_s,track,gaussians,objects,from_object")?;
        Some((b, e))
      }
      None => None,
    };
    Ok(ClientBuffer { core, row_bytes: catalog["row_bytes"].as_u64().context("catalog row_bytes")?, score_s: 0.0, warned: false, log })
  }

  pub fn set_score_s(&mut self, s: f64) {
    self.score_s = s;
  }

  /// Once per request-loop tick at time t (s) and trace frame `frame`: `Buffer::tick` at that frame's pose, then the logs.
  /// Returns the evicted tracks.
  pub fn tick(&mut self, t: f64, frame: usize, trace: &NeRfDatasetJson, evictable: &[bool], future_poses: &[C2w], q_future: Option<&[f64]>) -> Result<Vec<usize>> {
    let started = std::time::Instant::now();
    let pose = &trace.frames[frame.min(trace.frames.len() - 1)].transform_matrix;
    let tick = self.core.tick(t, pose, trace.camera_angle_x as f64, evictable, future_poses, q_future);
    if tick.over > 0 && !self.warned {
      warn!("[buffer] {} Gaussians over the limit of {} (arrivals between two ticks)", tick.over, self.core.limit);
      self.warned = true;
    }
    if let Some((b, e)) = &mut self.log {
      for ev in &tick.evicted {
        writeln!(e, "{:.6},{},{},{},{}", t, ev.track, ev.gaussians, ev.objects, ev.from_object)?;
      }
      writeln!(
        b,
        "{:.6},{},{:.3},{},{},{},{},{},{},{:.3},{}",
        t,
        tick.held,
        (tick.held * self.row_bytes) as f64 / 1e6,
        self.core.limit,
        tick.over,
        tick.evicted.len(),
        tick.evicted.iter().map(|ev| ev.gaussians).sum::<u64>(),
        tick.rerequests,
        tick.dropped,
        1e3 * (self.score_s + started.elapsed().as_secs_f64()),
        tick.evicted.iter().map(|ev| ev.objects).sum::<usize>()
      )?;
      b.flush()?;
      e.flush()?;
    }
    self.score_s = 0.0;
    Ok(tick.evicted.iter().map(|ev| ev.track).collect())
  }
}

/// The viewport predictor's poses the buffer policy looks at (`None` for policies that need none).
pub fn future_poses_for(policy: Policy, horizon_s: f64, true_future: bool) -> Option<crate::estimates::FuturePoses> {
  (policy.uses_quality() || policy.uses_visibility()).then(|| crate::estimates::FuturePoses::new(horizon_s, true_future))
}

#[cfg(test)]
mod tests {
  use super::Policy;

  #[test]
  fn no_eviction_is_named_none_on_the_command_line() {
    assert_eq!(<Policy as clap::ValueEnum>::from_str("none", false), Ok(Policy::NoEviction));
  }
}
