//! LTS-like whole-tile requests for `-c moqsplat-view --delivery whole` (GS-MOQT todo item 14; Decisions 2026-11-10):
//! tile-based, non-progressive. Tile value = the tile-based ranking from `--priorities` (visibility ÷ distance from the
//! client's own pose, `data/<scene>_client_tiles_file_order`); only tiles in view are requested (LTS §4.1: "only
//! considers visible TUs"); a requested tile is sent to its end and never re-ranked; a tile counts only once its last
//! object is in (GS-MOQT edge/eval_scene.py; the client renders nothing, so the scorer applies it).
//!
//! How many in flight: the best unrequested tiles in view are requested while the bytes still outstanding plus the
//! tile fit one window's budget = `--known-mbps` x `WINDOW_MS` (LTS Eq. 2b bit budget B per allocation window; LMG's
//! client `scheduler.rs`: `budget_bytes` per `DECISION_WINDOW_MS` = 500 ms); a tile that does not fit is skipped for a
//! smaller one, as LMG does. The best tile that does not fit goes out once the outstanding bytes fall to the refill
//! threshold = `--known-mbps` x (2 request-loop ticks + round trip): the decision waits up to one tick, the request
//! one round trip, plus one tick of margin, so a tile larger than the budget follows its predecessor without an idle
//! link. The round trip counts at most one tick: the smoothed RTT grows with the queue this rule builds. Cost: up to
//! the threshold plus one tile is queued, and a requested tile keeps its priority. `--known-mbps` is the true link cap
//! (full knowledge, until the client bandwidth estimate replaces it); under a network trace the threshold stays at the
//! cap, so a slower link holds a longer queue.

use crate::tile_model::tiles_in_view;
use anyhow::{Context, Result};

pub const WINDOW_MS: u64 = 500;
/// Square image for the in-view test, as GS-MOQT config/gsmoqt.yaml render 1600 x 1600.
const SQUARE: u32 = 1600;

pub struct WholeTile {
  mn: Vec<[f32; 3]>,
  mx: Vec<[f32; 3]>,
  budget: f64,
  /// bytes per second of the link
  rate: f64,
  /// MoQ priority of each requested track, fixed at its request (None = not requested)
  prio: Vec<Option<u8>>,
}

impl WholeTile {
  pub fn new(catalog: &serde_json::Value, known_mbps: f64) -> Result<Self> {
    if catalog["n_layers"].as_u64() != Some(1) {
      anyhow::bail!("--delivery whole: one order per tile only (tile-based dataset)");
    }
    if known_mbps <= 0.0 {
      anyhow::bail!("--delivery whole needs --known-mbps (bytes in flight per {WINDOW_MS} ms window)");
    }
    let boxes = |k: &str| -> Result<Vec<[f32; 3]>> {
      let v: Vec<[f64; 3]> =
        serde_json::from_value(catalog[k].clone()).with_context(|| format!("--delivery whole: catalog has no {k}"))?;
      Ok(v.iter().map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect())
    };
    let mn = boxes("tile_min_corners")?;
    let n = mn.len();
    Ok(WholeTile { mn, mx: boxes("tile_max_corners")?, budget: known_mbps * 1e6 / 8.0 * WINDOW_MS as f64 / 1e3, rate: known_mbps * 1e6 / 8.0, prio: vec![None; n] })
  }

  /// A buffer eviction cancelled tile `i`: it counts as never requested and may be requested again.
  pub fn evicted(&mut self, i: usize) {
    self.prio[i] = None;
  }

  /// Priorities per track (None = not requested). `c2w`, `fov_x` = the client's pose; `rank_prio[g]` = the tile
  /// ranking (0 = best); `size`, `got` = bytes per track; `tick_s`, `rtt_s` = request-loop period and round trip.
  pub fn plan(&mut self, c2w: &[[f32; 4]; 4], fov_x: f64, rank_prio: &[u8], size: &[u64], got: &[u64], tick_s: f64, rtt_s: f64) -> Vec<Option<u8>> {
    let refill = self.rate * (2.0 * tick_s + rtt_s.min(tick_s));
    let mut out: f64 = (0..self.prio.len()).filter(|&i| self.prio[i].is_some()).map(|i| size[i].saturating_sub(got[i]) as f64).sum();
    let mut pose = [[0.0f64; 4]; 4];
    for i in 0..4 {
      for j in 0..4 {
        pose[i][j] = c2w[i][j] as f64;
      }
    }
    let vis = tiles_in_view(&self.mn, &self.mx, &pose, fov_x, SQUARE, SQUARE);
    let mut cand: Vec<usize> = (0..self.prio.len()).filter(|&g| vis[g] && self.prio[g].is_none()).collect();
    cand.sort_by_key(|&g| rank_prio[g]);
    for g in cand {
      if out <= refill || out + size[g] as f64 <= self.budget {
        self.prio[g] = Some(rank_prio[g]);
        out += size[g] as f64;
      }
    }
    self.prio.clone()
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  // tiles 0, 1 ahead of a camera at the origin looking along -z, tile 2 behind
  fn wt(mbps: f64) -> WholeTile {
    let cat = serde_json::json!({
      "n_layers": 1,
      "tile_min_corners": [[-1.0, -1.0, -6.0], [-1.0, -1.0, -12.0], [-1.0, -1.0, 4.0]],
      "tile_max_corners": [[1.0, 1.0, -4.0], [1.0, 1.0, -10.0], [1.0, 1.0, 6.0]],
    });
    WholeTile::new(&cat, mbps).unwrap()
  }
  const EYE: [[f32; 4]; 4] = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]];

  #[test]
  fn visible_tiles_by_rank_within_budget() {
    let mut w = wt(8.0); // 0.5 MB per window
    let size = [400_000, 300_000, 100];
    // tile 1 ranked first; 0.4 MB + 0.3 MB > 0.5 MB, so only tile 1 goes, and never tile 2 (behind)
    let p = w.plan(&EYE, 1.0, &[10, 0, 5], &size, &[0, 0, 0], 0.0, 0.0);
    assert_eq!(p, vec![None, Some(0), None]);
    // 0.2 MB of tile 1 outstanding: tile 0 does not fit yet
    assert_eq!(w.plan(&EYE, 1.0, &[10, 0, 5], &size, &[0, 100_000, 0], 0.0, 0.0), p);
    // 0.1 MB outstanding: tile 0 fits, keeps the priority it is requested with
    assert_eq!(w.plan(&EYE, 1.0, &[0, 10, 5], &size, &[0, 200_000, 0], 0.0, 0.0), vec![Some(0), Some(0), None]);
  }

  #[test]
  fn evicted_tile_is_no_longer_outstanding_and_can_be_requested_again() {
    let mut w = wt(8.0); // 0.5 MB per window
    let size = [400_000, 300_000, 100];
    assert_eq!(w.plan(&EYE, 1.0, &[10, 0, 5], &size, &[0, 0, 0], 0.0, 0.0), vec![None, Some(0), None]);
    // tile 1 evicted (nothing of it held): its 0.3 MB no longer blocks tile 0, which now ranks first
    w.evicted(1);
    assert_eq!(w.plan(&EYE, 1.0, &[0, 10, 5], &size, &[0, 0, 0], 0.0, 0.0), vec![Some(0), None, None]);
    // tile 0 complete: tile 1 is requested again
    assert_eq!(w.plan(&EYE, 1.0, &[0, 10, 5], &size, &[400_000, 0, 0], 0.0, 0.0), vec![Some(0), Some(10), None]);
  }

  #[test]
  fn oversized_tile_goes_when_nothing_is_outstanding() {
    let mut w = wt(1.0); // 62.5 kB per window
    let p = w.plan(&EYE, 1.0, &[0, 1, 2], &[400_000, 300_000, 100], &[0, 0, 0], 0.0, 0.0);
    assert_eq!(p, vec![Some(0), None, None]);
  }

  #[test]
  fn oversized_tile_follows_when_outstanding_is_below_refill_threshold() {
    let rank = [0, 1, 2];
    let size = [400_000, 300_000, 100];
    // 8 Mbit/s = 1 MB/s; budget 0.5 MB < both tiles; threshold = 1 MB/s x (2 x 0.08 s + 0.04 s) = 200 kB
    let plan_at = |got: [u64; 3], rtt: f64| {
      let mut w = wt(8.0);
      w.plan(&EYE, 1.0, &rank, &size, &[0, 0, 0], 0.08, rtt);
      w.plan(&EYE, 1.0, &rank, &size, &got, 0.08, rtt)
    };
    // 150 kB of tile 0 outstanding, below the threshold: tile 1 goes
    assert_eq!(plan_at([250_000, 0, 0], 0.04), vec![Some(0), Some(1), None]);
    // 250 kB outstanding, above it: tile 1 waits
    assert_eq!(plan_at([150_000, 0, 0], 0.04), vec![Some(0), None, None]);
    // a round trip inflated by the queue counts one tick at most (threshold 240 kB, not 1.16 MB): still waits
    assert_eq!(plan_at([150_000, 0, 0], 1.0), vec![Some(0), None, None]);
  }
}
