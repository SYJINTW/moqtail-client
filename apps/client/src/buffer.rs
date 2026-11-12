//! Client buffer limit and replacement for `-c moqsplat-view` (`--buffer-mb`, off by default; GS-MOQT todo "Client
//! buffer management"). The buffer holds decoded Gaussians: occupancy = Gaussians held x the catalog's `row_bytes`
//! (236 B). An evicted Gaussian is gone; the client can only request it again.
//!
//! - Unit of eviction: one track (one tile in one order). All its Gaussians go at once; the track is unsubscribed and
//!   counts as never requested, so the request loop may SUBSCRIBE it again from object 0 and, for canonical-D, pick
//!   the direction nearest to the pose of that moment.
//! - Score per track, the lowest is evicted first (`--buffer-policy`):
//!   `lru`: last tick its tile was in view (ties: oldest last arrival);
//!   `lfu`: number of ticks its tile was in view (ties: lru);
//!   `visibility` (old name `predictive`): its tile is in view now or at a pose predicted 0.25, 0.5, 0.75 or 1 x the
//!   horizon ahead (linear regression per pose component over the last 0.5 s of the client's own poses, L3GS §3.4;
//!   todo Decisions 2026-11-10), then nearest to the predicted positions first;
//!   `quality`: the tile quality model's q̂ of its tile, the maximum over the current pose and the viewport
//!   predictor's poses 0.25, 0.5, 0.75, 1 x the horizon ahead (computed by the request loop, `tick`'s `q_future`),
//!   divided by the Gaussians held on the track: the least predicted quality per byte freed goes first.
//! - Admission: while the buffer is full, a track not held is subscribed only if it scores above the lowest track
//!   held (else it would be the next victim). `quality` adds hysteresis: full = 95 % of the limit (eviction keeps the
//!   buffer just under the limit), a candidate must beat the victim's score by 25 %, scored per Gaussian of its whole
//!   track, and a track evicted less than the horizon ago is not subscribed again.
//! - Each tick evicts down to the limit minus what arrived during the last tick, so the next tick's arrivals fit.
//!   Arrivals between ticks can still pass the limit: logged as `over_limit` in buffer.csv, warned once.
//! - Objects of a track that is not subscribed now (evicted, still in flight) are dropped; an object already held is
//!   not counted twice.
//!
//! Logs: `<out>/buffer.csv` per tick, `<out>/evictions.csv` per evicted track; arrivals.csv gets a `kept` column
//! (0 = dropped). GS-MOQT `edge/eval_scene.py` replays both to score what the client held at each time.

use crate::nerf_trace::NeRfDatasetJson;
use crate::tile_model::tiles_in_view;
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::io::Write;
use tracing::warn;

#[derive(Clone, Copy, Debug, PartialEq, clap::ValueEnum)]
pub enum Policy {
  /// Tile out of view longest goes first
  Lru,
  /// Tile in view on the fewest ticks goes first
  Lfu,
  /// Tile not in view now nor within the horizon of the extrapolated path goes first, farthest first
  #[value(alias = "predictive")]
  Visibility,
  /// Least predicted tile quality (q̂ at the poses of the next horizon) per Gaussian held goes first
  Quality,
}

/// Fractions of the horizon the visibility policy looks at, and the pose history it fits on.
const AHEAD: [f64; 4] = [0.25, 0.5, 0.75, 1.0];
const HISTORY_S: f64 = 0.5;
/// The in-view test assumes a square image (fov_y = fov_x), as GS-MOQT config/gsmoqt.yaml render 1600 x 1600.
const SQUARE: u32 = 1600;
/// Quality policy hysteresis: share of the limit that counts as full, score margin a candidate must beat. A track
/// evicted stays out for the horizon.
const FULL_SHARE: f64 = 0.95;
const MARGIN: f64 = 1.25;

type Mat = [[f64; 4]; 4];

pub struct ClientBuffer {
  pub limit: u64,
  policy: Policy,
  horizon_s: f64,
  row_bytes: u64,
  n_layers: usize,
  mn: Vec<[f32; 3]>,
  mx: Vec<[f32; 3]>,
  centre: Vec<[f64; 3]>,
  /// per track: subscribed now (objects kept), object id -> (Gaussians, bytes), Gaussians and bytes held, last arrival
  active: Vec<bool>,
  held: Vec<HashMap<u64, (u64, u64)>>,
  rows: Vec<u64>,
  track_rows: Vec<u64>,
  bytes: Vec<u64>,
  last_arrival: Vec<f64>,
  evictions: Vec<u32>,
  evicted_at: Vec<f64>,
  now: f64,
  total: u64,
  /// per tile: last tick in view, ticks in view, visibility: in view soon, distance to the predicted positions
  last_used: Vec<f64>,
  uses: Vec<u64>,
  soon: Vec<bool>,
  dist: Vec<f64>,
  /// quality: q̂ of the tile, maximum over the poses of the next horizon
  q_future: Vec<f64>,
  /// since the last tick: Gaussians kept, objects dropped, re-requests
  tick_rows: u64,
  dropped: u64,
  rerequests: u64,
  warned: bool,
  log: Option<(std::io::BufWriter<std::fs::File>, std::io::BufWriter<std::fs::File>)>,
}

impl ClientBuffer {
  /// `limit` in Gaussians; tile boxes (`tile_min_corners`, `tile_max_corners`) from the dataset catalog.
  pub fn new(catalog: &serde_json::Value, limit: u64, policy: Policy, horizon_s: f64, out_dir: Option<&str>) -> Result<Self> {
    let boxes = |k: &str| -> Result<Vec<[f32; 3]>> {
      let v: Vec<[f64; 3]> = serde_json::from_value(catalog[k].clone())
        .with_context(|| format!("--buffer-mb needs tile boxes: catalog has no {k}"))?;
      Ok(v.iter().map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect())
    };
    let (mn, mx) = (boxes("tile_min_corners")?, boxes("tile_max_corners")?);
    let n_layers = catalog["n_layers"].as_u64().context("catalog n_layers")? as usize;
    let n = catalog["track_names"].as_array().context("catalog track_names")?.len();
    if mn.len() * n_layers != n {
      anyhow::bail!("catalog: {} tile boxes x {} layers != {} tracks", mn.len(), n_layers, n);
    }
    let centre = mn.iter().zip(&mx).map(|(a, b)| [0.5 * (a[0] + b[0]) as f64, 0.5 * (a[1] + b[1]) as f64, 0.5 * (a[2] + b[2]) as f64]).collect();
    let log = match out_dir {
      Some(d) => {
        let mut b = std::io::BufWriter::new(std::fs::File::create(format!("{d}/buffer.csv"))?);
        writeln!(b, "t_s,held_gaussians,held_mb,limit_gaussians,over_limit_gaussians,evicted_tracks,evicted_gaussians,rerequests,dropped_objects")?;
        let mut e = std::io::BufWriter::new(std::fs::File::create(format!("{d}/evictions.csv"))?);
        writeln!(e, "t_s,track,gaussians,objects")?;
        Some((b, e))
      }
      None => None,
    };
    let nt = mn.len();
    let offsets: Vec<u64> = serde_json::from_value(catalog["index_offsets"].clone()).context("catalog index_offsets")?;
    let track_rows = offsets.windows(2).map(|w| w[1] - w[0]).collect();
    Ok(ClientBuffer {
      limit,
      policy,
      horizon_s,
      row_bytes: catalog["row_bytes"].as_u64().context("catalog row_bytes")?,
      n_layers,
      mn,
      mx,
      centre,
      active: vec![false; n],
      held: vec![HashMap::new(); n],
      rows: vec![0; n],
      track_rows,
      bytes: vec![0; n],
      last_arrival: vec![f64::NEG_INFINITY; n],
      evictions: vec![0; n],
      evicted_at: vec![f64::NEG_INFINITY; n],
      now: 0.0,
      total: 0,
      last_used: vec![f64::NEG_INFINITY; nt],
      uses: vec![0; nt],
      soon: vec![false; nt],
      dist: vec![f64::INFINITY; nt],
      q_future: vec![0.0; nt],
      tick_rows: 0,
      dropped: 0,
      rerequests: 0,
      warned: false,
      log,
    })
  }

  /// An object of track i arrived at t: kept (true) unless the track is not subscribed now or the object is held.
  pub fn on_object(&mut self, t: f64, i: usize, obj: u64, rows: u64, bytes: u64) -> bool {
    if !self.active[i] || self.held[i].contains_key(&obj) {
      self.dropped += 1;
      return false;
    }
    self.held[i].insert(obj, (rows, bytes));
    self.rows[i] += rows;
    self.bytes[i] += bytes;
    self.total += rows;
    self.tick_rows += rows;
    self.last_arrival[i] = t;
    true
  }

  /// SUBSCRIBE sent for track i: its objects are kept from now on.
  pub fn on_subscribe(&mut self, i: usize) {
    self.active[i] = true;
    if self.evictions[i] > 0 {
      self.rerequests += 1;
    }
  }

  /// Bytes of track i held (the request loop's received count).
  pub fn bytes_held(&self, i: usize) -> u64 {
    self.bytes[i]
  }

  #[cfg(test)]
  fn held_gaussians(&self) -> u64 {
    self.total
  }

  fn score(&self, i: usize) -> (f64, f64) {
    let g = i / self.n_layers;
    match self.policy {
      Policy::Lru => (self.last_used[g], self.last_arrival[i]),
      Policy::Lfu => (self.uses[g] as f64, self.last_used[g]),
      Policy::Visibility => (if self.soon[g] { 1.0 } else { 0.0 }, -self.dist[g]),
      Policy::Quality => {
        let rows = if self.rows[i] > 0 { self.rows[i] } else { self.track_rows[i] };
        (self.q_future[g] / rows.max(1) as f64, -(self.rows[i] as f64))
      }
    }
  }

  fn victim(&self, evictable: &[bool]) -> Option<usize> {
    (0..self.rows.len())
      .filter(|&i| self.rows[i] > 0 && evictable[i])
      .min_by(|&a, &b| self.score(a).partial_cmp(&self.score(b)).unwrap_or(std::cmp::Ordering::Equal))
  }

  /// May track i (not held) be subscribed now? Always while the buffer has room; when full only if it scores above
  /// the lowest track held.
  pub fn admit(&self, i: usize, evictable: &[bool]) -> bool {
    let quality = self.policy == Policy::Quality;
    if quality && self.now - self.evicted_at[i] < self.horizon_s {
      return false;
    }
    let full = if quality { self.total as f64 >= FULL_SHARE * self.limit as f64 } else { self.total >= self.limit };
    if !full {
      return true;
    }
    match self.victim(evictable) {
      Some(v) if quality => self.score(i).0 > MARGIN * self.score(v).0,
      Some(v) => self.score(i) > self.score(v),
      None => true,
    }
  }

  /// Once per request-loop tick at time t (s) and trace frame `frame`: update the tile use counts from the pose,
  /// evict, log. `evictable[i]` = track i may be evicted (its subscription is set up). `q_future` = per tile q̂,
  /// maximum over the poses of the next horizon (quality policy). Returns the evicted tracks.
  pub fn tick(&mut self, t: f64, frame: usize, trace: &NeRfDatasetJson, fps: u32, evictable: &[bool], q_future: Option<&[f64]>) -> Result<Vec<usize>> {
    self.now = t;
    if let Some(q) = q_future {
      self.q_future.copy_from_slice(q);
    }
    let f = frame.min(trace.frames.len() - 1);
    let fov = trace.camera_angle_x as f64;
    let pose = to_f64(&trace.frames[f].transform_matrix);
    let now = tiles_in_view(&self.mn, &self.mx, &pose, fov, SQUARE, SQUARE);
    for (g, &v) in now.iter().enumerate() {
      if v {
        self.last_used[g] = t;
        self.uses[g] += 1;
      }
    }
    if self.policy == Policy::Visibility {
      // the client's own past poses only: frames in the last HISTORY_S up to the current one
      let first = f.saturating_sub((HISTORY_S * fps as f64).round() as usize);
      let hist: Vec<(f64, Mat)> = (first..=f).map(|k| (k as f64 / fps as f64, to_f64(&trace.frames[k].transform_matrix))).collect();
      let preds: Vec<Mat> = AHEAD.iter().map(|&h| predict_pose(&hist, f as f64 / fps as f64 + h * self.horizon_s)).collect();
      self.soon = now.clone();
      for p in &preds {
        for (g, v) in tiles_in_view(&self.mn, &self.mx, p, fov, SQUARE, SQUARE).into_iter().enumerate() {
          self.soon[g] |= v;
        }
      }
      for (g, c) in self.centre.iter().enumerate() {
        self.dist[g] = preds.iter().map(|p| dist3(c, &[p[0][3], p[1][3], p[2][3]])).fold(f64::INFINITY, f64::min);
      }
    }
    let over = self.total.saturating_sub(self.limit);
    if over > 0 && !self.warned {
      warn!("[buffer] {} Gaussians over the limit of {} (arrivals between two ticks)", over, self.limit);
      self.warned = true;
    }
    let target = self.limit.saturating_sub(self.tick_rows);
    let mut out = vec![];
    let mut ev_rows = 0;
    while self.total > target {
      let Some(i) = self.victim(evictable) else { break };
      if let Some((_, e)) = &mut self.log {
        writeln!(e, "{:.6},{},{},{}", t, i, self.rows[i], self.held[i].len())?;
      }
      ev_rows += self.rows[i];
      self.total -= self.rows[i];
      self.rows[i] = 0;
      self.bytes[i] = 0;
      self.held[i].clear();
      self.active[i] = false;
      self.evictions[i] += 1;
      self.evicted_at[i] = t;
      out.push(i);
    }
    if let Some((b, e)) = &mut self.log {
      writeln!(
        b,
        "{:.6},{},{:.3},{},{},{},{},{},{}",
        t,
        self.total,
        (self.total * self.row_bytes) as f64 / 1e6,
        self.limit,
        over,
        out.len(),
        ev_rows,
        self.rerequests,
        self.dropped
      )?;
      b.flush()?;
      e.flush()?;
    }
    self.tick_rows = 0;
    self.rerequests = 0;
    self.dropped = 0;
    Ok(out)
  }
}

fn to_f64(m: &[[f32; 4]; 4]) -> Mat {
  let mut o = [[0.0; 4]; 4];
  for i in 0..4 {
    for j in 0..4 {
      o[i][j] = m[i][j] as f64;
    }
  }
  o
}

fn dist3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
  ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn norm(v: [f64; 3]) -> [f64; 3] {
  let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
  [v[0] / n, v[1] / n, v[2] / n]
}

/// NeRF camera-to-world pose at time `at` from a linear fit (least squares in time) of the position, up (column 1)
/// and back (column 2) vectors over `hist` (time s, pose); one sample = that pose. Axes re-orthonormalised.
pub fn predict_pose(hist: &[(f64, Mat)], at: f64) -> Mat {
  let n = hist.len() as f64;
  let tm = hist.iter().map(|h| h.0).sum::<f64>() / n;
  let var = hist.iter().map(|h| (h.0 - tm).powi(2)).sum::<f64>();
  let fit = |r: usize, c: usize| {
    let ym = hist.iter().map(|h| h.1[r][c]).sum::<f64>() / n;
    let slope = if var > 0.0 { hist.iter().map(|h| (h.0 - tm) * (h.1[r][c] - ym)).sum::<f64>() / var } else { 0.0 };
    ym + slope * (at - tm)
  };
  let back = norm([fit(0, 2), fit(1, 2), fit(2, 2)]);
  let u = [fit(0, 1), fit(1, 1), fit(2, 1)];
  let d = u[0] * back[0] + u[1] * back[1] + u[2] * back[2];
  let up = norm([u[0] - d * back[0], u[1] - d * back[1], u[2] - d * back[2]]);
  let right = [up[1] * back[2] - up[2] * back[1], up[2] * back[0] - up[0] * back[2], up[0] * back[1] - up[1] * back[0]];
  let pos = [fit(0, 3), fit(1, 3), fit(2, 3)];
  let mut m = [[0.0; 4]; 4];
  for r in 0..3 {
    m[r] = [right[r], up[r], back[r], pos[r]];
  }
  m[3] = [0.0, 0.0, 0.0, 1.0];
  m
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::nerf_trace::NeRfFrameJson;

  /// Three tiles of one layer along z: tile 0 at z = -5 (ahead of a camera at the origin looking along -z), tile 1 at
  /// z = +5 (behind), tile 2 at x = +5, z = -5 (off to the right, outside a 60° view).
  fn buffer(policy: Policy, limit: u64) -> ClientBuffer {
    let cat = serde_json::json!({
      "track_names": ["a", "b", "c"], "n_layers": 1, "row_bytes": 236,
      "tile_min_corners": [[-1.0, -1.0, -6.0], [-1.0, -1.0, 4.0], [20.0, -1.0, -6.0]],
      "tile_max_corners": [[1.0, 1.0, -4.0], [1.0, 1.0, 6.0], [22.0, 1.0, -4.0]],
      "index_offsets": [0, 100, 200, 300],
    });
    ClientBuffer::new(&cat, limit, policy, 1.0, None).unwrap()
  }

  fn pose(x: f32, z: f32) -> [[f32; 4]; 4] {
    [[1., 0., 0., x], [0., 1., 0., 0.], [0., 0., 1., z], [0., 0., 0., 1.]]
  }

  fn trace(frames: Vec<[[f32; 4]; 4]>) -> NeRfDatasetJson {
    NeRfDatasetJson {
      camera_angle_x: 1.0, // ~57°
      frames: frames.into_iter().map(|m| NeRfFrameJson { file_path: String::new(), transform_matrix: m, t: None }).collect(),
    }
  }

  fn fill(b: &mut ClientBuffer, t: f64, i: usize, objs: u64) {
    b.on_subscribe(i);
    for o in 0..objs {
      assert!(b.on_object(t, i, o, 10, 100));
    }
  }

  const ALL: [bool; 3] = [true; 3];

  #[test]
  fn objects_kept_once_and_only_while_subscribed() {
    let mut b = buffer(Policy::Lru, 1000);
    assert!(!b.on_object(0.0, 0, 0, 10, 100)); // not subscribed
    b.on_subscribe(0);
    assert!(b.on_object(0.0, 0, 0, 10, 100));
    assert!(!b.on_object(0.1, 0, 0, 10, 100)); // duplicate
    assert_eq!((b.held_gaussians(), b.bytes_held(0)), (10, 100));
  }

  #[test]
  fn headroom_is_last_ticks_arrivals() {
    let mut b = buffer(Policy::Lru, 25);
    let tr = trace(vec![pose(0., 0.)]);
    fill(&mut b, 0.0, 1, 1); // behind: never in view
    fill(&mut b, 0.1, 2, 1); // off to the side: never in view, later arrival
    fill(&mut b, 0.2, 0, 1); // ahead
    // 30 held, 30 arrived during this tick: evict to 25 - 30 → 0, in score order
    assert_eq!(b.tick(0.3, 0, &tr, 15, &ALL, None).unwrap(), vec![1, 2, 0]);
  }

  #[test]
  fn lru_order_and_rerequest() {
    let mut b = buffer(Policy::Lru, 30);
    let tr = trace(vec![pose(0., 0.)]);
    fill(&mut b, 0.0, 1, 1);
    fill(&mut b, 0.1, 2, 1);
    fill(&mut b, 0.2, 0, 1);
    b.tick(0.3, 0, &tr, 15, &ALL, None).unwrap(); // headroom 30 → target 0: all evicted
    assert_eq!(b.held_gaussians(), 0);
    // second round: steady state, nothing arrived during the tick before
    fill(&mut b, 0.4, 1, 2);
    fill(&mut b, 0.5, 2, 1);
    fill(&mut b, 0.6, 0, 1);
    b.tick_rows = 0;
    // 40 held, limit 30: tile 1 (never in view, oldest arrival) goes
    assert_eq!(b.tick(0.7, 0, &tr, 15, &ALL, None).unwrap(), vec![1]);
    assert_eq!(b.held_gaussians(), 20);
    b.on_subscribe(1);
    assert_eq!(b.rerequests, 1);
  }

  #[test]
  fn lfu_keeps_the_tile_seen_most_often() {
    let mut b = buffer(Policy::Lfu, 20);
    // camera looks at tile 2 for one tick, then at tile 0 for three
    let tr = trace(vec![pose(21., 0.), pose(0., 0.)]);
    fill(&mut b, 0.0, 0, 1);
    fill(&mut b, 0.0, 2, 1);
    b.tick_rows = 0;
    b.tick(0.1, 0, &tr, 15, &ALL, None).unwrap();
    for k in 0..3 {
      b.tick(0.2 + k as f64 * 0.1, 1, &tr, 15, &ALL, None).unwrap();
    }
    fill(&mut b, 0.6, 1, 1); // 30 > 20
    b.tick_rows = 0;
    // uses: tile 0 = 3, tile 2 = 1, tile 1 = 0 → 1 goes; then 30 - 10 = 20 ≤ 20 stops
    assert_eq!(b.tick(0.7, 1, &tr, 15, &ALL, None).unwrap(), vec![1]);
    fill(&mut b, 0.8, 1, 2); // 40: tile 1 (0 uses, 20) alone brings it to 20
    b.tick_rows = 0;
    assert_eq!(b.tick(0.9, 1, &tr, 15, &ALL, None).unwrap(), vec![1]);
    fill(&mut b, 1.0, 1, 1); // 30: tile 1 again
    fill(&mut b, 1.0, 1, 0);
    b.tick_rows = 0;
    b.limit = 10;
    assert_eq!(b.tick(1.1, 1, &tr, 15, &ALL, None).unwrap(), vec![1, 2]); // then tile 2 (1 use) before tile 0 (5 uses)
  }

  #[test]
  fn visibility_keeps_the_tile_ahead_of_the_motion() {
    let mut b = buffer(Policy::Visibility, 20);
    // camera moving +x at 30 units/s looking along -z, now at the origin: tile 2 (x = 21) comes into view within 1 s
    let frames: Vec<_> = (0..8).map(|k| pose(2.0 * (k as f32 - 7.0), 0.)).collect();
    let tr = trace(frames);
    fill(&mut b, 0.0, 0, 1);
    fill(&mut b, 0.0, 1, 1);
    fill(&mut b, 0.0, 2, 1);
    b.tick_rows = 0;
    // tile 1 (behind, never soon) goes; tiles 0 (in view now) and 2 (in view ~1 s ahead) stay
    assert_eq!(b.tick(0.5, 7, &tr, 15, &ALL, None).unwrap(), vec![1]);
    assert!(b.soon[0] && b.soon[2] && !b.soon[1]);
  }

  #[test]
  fn admission_when_full() {
    let mut b = buffer(Policy::Lru, 20);
    let tr = trace(vec![pose(0., 0.)]);
    fill(&mut b, 0.0, 1, 1);
    fill(&mut b, 0.0, 2, 1);
    b.tick_rows = 0;
    b.tick(0.1, 0, &tr, 15, &ALL, None).unwrap(); // full, nothing evicted (20 ≤ 20)
    assert!(b.admit(0, &ALL)); // tile 0 in view now: beats the lowest held
    let mut c = buffer(Policy::Lru, 20);
    fill(&mut c, 0.0, 0, 1);
    fill(&mut c, 0.0, 2, 1);
    c.tick_rows = 0;
    c.tick(0.1, 0, &tr, 15, &ALL, None).unwrap();
    assert!(!c.admit(1, &ALL)); // tile 1 never in view: would be the next victim
  }

  #[test]
  fn quality_evicts_least_value_per_gaussian_with_cooldown() {
    let mut b = buffer(Policy::Quality, 25);
    let tr = trace(vec![pose(0., 0.)]);
    fill(&mut b, 0.0, 0, 1);
    fill(&mut b, 0.0, 1, 1);
    fill(&mut b, 0.0, 2, 2); // 40 held: q 0.0 / 10, 5.0 / 10, 1.0 / 20
    b.tick_rows = 0;
    assert_eq!(b.tick(0.5, 0, &tr, 15, &ALL, Some(&[0.0, 5.0, 1.0])).unwrap(), vec![0, 2]);
    assert!(!b.admit(0, &ALL)); // evicted 0 s ago: stays out for the horizon (1 s)
    b.tick(1.6, 0, &tr, 15, &ALL, Some(&[0.0, 5.0, 1.0])).unwrap();
    assert!(b.admit(0, &ALL)); // 10 of 25 held: not full
  }

  #[test]
  fn quality_admission_needs_a_margin_when_full() {
    let mut b = buffer(Policy::Quality, 20);
    let tr = trace(vec![pose(0., 0.)]);
    fill(&mut b, 0.0, 0, 1);
    fill(&mut b, 0.0, 1, 1); // 20 held = full
    b.tick_rows = 0;
    // victim: track 0 at 1.0 / 10 = 0.1 per Gaussian; candidate 2 (100 Gaussians in all): 20 / 100 = 0.2 > 0.125
    b.tick(0.1, 0, &tr, 15, &ALL, Some(&[1.0, 3.0, 20.0])).unwrap();
    assert!(b.admit(2, &ALL));
    b.tick(0.2, 0, &tr, 15, &ALL, Some(&[1.0, 3.0, 11.0])).unwrap(); // 0.11 < 0.125
    assert!(!b.admit(2, &ALL));
  }

  #[test]
  fn not_evictable_tracks_stay() {
    let mut b = buffer(Policy::Lru, 5);
    let tr = trace(vec![pose(0., 0.)]);
    fill(&mut b, 0.0, 1, 1);
    b.tick_rows = 0;
    assert!(b.tick(0.1, 0, &tr, 15, &[true, false, true], None).unwrap().is_empty());
  }

  #[test]
  fn linear_pose_prediction() {
    let h: Vec<(f64, Mat)> = (0..5).map(|k| (k as f64 * 0.1, to_f64(&pose(k as f32, 0.)))).collect();
    let p = predict_pose(&h, 1.4);
    assert!((p[0][3] - 14.0).abs() < 1e-9 && p[2][2] > 0.999); // 10 units/s along x, orientation kept
    let one = predict_pose(&h[..1], 5.0);
    assert!(one[0][3].abs() < 1e-12);
  }
}
