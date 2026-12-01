//! Client buffer limit and replacement: what is held, each track's score, the victim, admission. Decisions only, no disk and
//! no runtime (the Rust client's `apps/client/src/buffer.rs` wraps it and writes the logs). The buffer holds decoded
//! Gaussians: occupancy = Gaussians held x the catalog's `row_bytes` (236 B). An evicted Gaussian is gone; the client can
//! only request it again.
//!
//! - Unit of eviction (`Unit`, `--buffer-unit`). `track` (the submitted paper's method): one track (one tile in one order).
//!   All its Gaussians go at once; the track is unsubscribed and counts as never requested, so the request loop may
//!   SUBSCRIBE it again from object 0 and, for VCUTS (Client), pick the direction nearest to the pose of that moment.
//!   `object` (policies `quality` and `visibility-quality` with a `_held` score, one track per tile): one MoQ object, the
//!   last one the victim track holds. A track's objects are in falling energy order, so its last object is the one it
//!   loses least with; the track is scored by that object, q̂ x e_object / E_track, and keeps its first objects. It is
//!   unsubscribed, and the request loop may SUBSCRIBE it again from its first object not held (`next_object`), when that
//!   object scores 25 % above the lowest object held. Under `visibility-quality` a tile out of view now and soon still goes
//!   whole (visibility first); under `quality` it loses its objects one by one like any other.
//! - Score per track, the lowest is evicted first (`--buffer-policy`):
//!   `lru`: last tick its tile was in view (ties: oldest last arrival);
//!   `lfu`: number of ticks its tile was in view (ties: lru);
//!   `visibility` (old name `predictive`): its tile is in view now or at a pose predicted 0.25, 0.5, 0.75 or 1 x the
//!   horizon ahead (the viewport predictor, `estimates::FuturePoses`, the same poses as `quality`; L3GS §3.4; todo
//!   Decisions 2026-11-10), then nearest to the predicted positions first;
//!   `quality`: the tile quality model's q̂ of its tile over the current pose and the viewport predictor's poses 0.25, 0.5,
//!   0.75, 1 x the horizon ahead (poses `tick`'s `future_poses`, q̂ computed by the request loop, `tick`'s `q_future`), the
//!   lowest goes first. `QualityScore` (`--buffer-quality-score`, user 2026-11-19) picks the variant: q̂ as the maximum or
//!   the mean over the five poses, with or without the view test (`--buffer-quality-view-test`: q̂ is 0 at a pose where the tile is
//!   out of view; false = every pose contributes the model's prediction for the tile, in view or not), and with or without the factor E_held / E (the energy of the track's objects the client
//!   holds over the track's energy, catalog `object_weight` / `track_weight`). No division by the Gaussians held (user
//!   2026-11-19: wrong);
//!   `visibility-quality` (user 2026-11-16, their reading of v_k x q_k: "Visibility first, then quality"): tracks whose
//!   tile is not in view now or soon go first, farthest first (as `visibility`); among the rest the lowest quality score
//!   (as `quality`);
//!   `none` (the baselines, user 2026-11-18: "no eviction for the systems who don't do eviction"): nothing is evicted;
//!   once full no track is subscribed, arrivals that would pass the limit are dropped (counted in `dropped`), and the
//!   server-ranked selector is never told the buffer is full (the baselines have no buffer control).
//! - Admission (every other policy): full = 95 % of the limit (eviction keeps the buffer just under the limit); while full, a
//!   track not held is subscribed only if it scores above the lowest track held (else it would be the next victim),
//!   and a track evicted less than the horizon ago is not subscribed again (without both, the track evicted last is
//!   requested again at once because eviction just made room: the link carries data that is dropped next tick).
//!   `quality` also needs a 25 % better score than the victim (a candidate not held is scored with the energy share it holds
//!   after its first object, so it is not the next victim once that object is in); so does `visibility-quality` when both are in view now or soon.
//! - Each tick evicts down to the limit minus what arrived during the last tick, so the next tick's arrivals fit.
//!   Arrivals between ticks can still pass the limit: logged as `over_limit` in buffer.csv, warned once.
//! - Objects of a track that is not subscribed now (evicted, still in flight) are dropped; an object already held is
//!   not counted twice.
//!
//! Server-ranked methods (`-c server-ranked`, `policy/server_ranked.rs`): the unit is one tile (one layer), the server sends batches of
//! Gaussians, so no request loop: `on_rows` counts the rows of a tile that arrived in a batch, `take_report` hands the
//! tiles evicted since the last pose object and whether the buffer is full to the pose object (the server marks them
//! not sent), and a batch whose `pose_frame` is older than the pose object that reported a tile's eviction is dropped
//! for that tile: the server chose it before it knew.

use crate::tile_model::{QualityScore, VisBox, tile_boxes, tiles_in_view, view_boxes};
use anyhow::{Context, Result};
use predictors::viewport::C2w;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "clap", derive(clap::ValueEnum))]
pub enum Policy {
  /// Tile out of view longest goes first
  Lru,
  /// Tile in view on the fewest ticks goes first
  Lfu,
  /// Tile not in view now nor within the horizon of the extrapolated path goes first, farthest first
  #[cfg_attr(feature = "clap", value(alias = "predictive"))]
  Visibility,
  /// Least predicted tile quality (q̂ at the poses of the next horizon, `QualityScore`) goes first
  Quality,
  /// Visibility first (not in view now nor soon, farthest first), then the least quality score
  VisibilityQuality,
  /// No eviction, for the baselines (their papers have no buffer control; user 2026-11-18: "no eviction for the systems
  /// who don't do eviction"): once full, what is held stays and arrivals that no longer fit are dropped
  #[cfg_attr(feature = "clap", value(name = "none"))]
  NoEviction,
}

/// What one eviction step removes (`--buffer-unit`).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "clap", derive(clap::ValueEnum))]
pub enum Unit {
  /// A whole track (the submitted paper's method)
  Track,
  /// One MoQ object, the last one a track holds; with policy visibility-quality a track whose tile is not in view now nor soon still goes whole
  Object,
}

impl Policy {
  /// Needs the tile quality model's q̂ of the next horizon (`tick`'s `q_future`).
  pub fn uses_quality(self) -> bool {
    matches!(self, Policy::Quality | Policy::VisibilityQuality)
  }

  pub fn uses_visibility(self) -> bool {
    matches!(self, Policy::Visibility | Policy::VisibilityQuality)
  }
}

/// Admission: share of the limit that counts as full (every policy), score margin a quality candidate must beat. A
/// track evicted stays out for the horizon (every policy).
const FULL_SHARE: f64 = 0.95;
const MARGIN: f64 = 1.25;

type Mat = [[f64; 4]; 4];

pub struct Buffer {
  pub limit: u64,
  policy: Policy,
  unit: Unit,
  score: QualityScore,
  horizon_s: f64,
  row_bytes: u64,
  n_layers: usize,
  /// render size (`--width`, `--height`): the in-view test's image
  size: (u32, u32),
  mn: Vec<[f32; 3]>,
  mx: Vec<[f32; 3]>,
  centre: Vec<[f64; 3]>,
  /// per track: subscribed now (objects kept), object id -> (Gaussians, bytes), Gaussians and bytes held, last arrival
  active: Vec<bool>,
  held: Vec<BTreeMap<u64, (u64, u64)>>,
  rows: Vec<u64>,
  /// per track, `QualityScore::MaxHeld` / `MeanHeld`: energy of each object (catalog `object_weight`), of the track, held now
  object_energy: Vec<Vec<f64>>,
  track_energy: Vec<f64>,
  held_energy: Vec<f64>,
  bytes: Vec<u64>,
  last_arrival: Vec<f64>,
  evictions: Vec<u32>,
  evicted_at: Vec<f64>,
  /// server batches: tile evicted, not reported yet (its rows are dropped); batches older than this pose frame are
  /// dropped for the tile
  unreported: Vec<bool>,
  drop_before: Vec<u32>,
  now: f64,
  total: u64,
  /// per tile: last tick in view, ticks in view; visibility, visibility-quality: in view soon, distance to the predicted positions
  last_used: Vec<f64>,
  uses: Vec<u64>,
  soon: Vec<bool>,
  dist: Vec<f64>,
  /// quality, visibility-quality: q̂ of the tile over the poses of the next horizon (maximum or mean, `QualityScore`)
  q_future: Vec<f64>,
  /// since the last tick: Gaussians kept, Gaussians dropped, re-requests
  tick_rows: u64,
  dropped: u64,
  rerequests: u64,
}

/// What a tick evicted of one track: Gaussians, objects, and the first object that went (0 = the whole track; the objects
/// before it stay held).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Eviction {
  pub track: usize,
  pub gaussians: u64,
  pub objects: usize,
  pub from_object: u64,
}

/// What one tick did, for the caller's logs: the evictions in order, Gaussians held after them, Gaussians over the limit
/// before them, and since the tick before: SUBSCRIBEs of a track evicted earlier, Gaussians dropped on arrival.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tick {
  pub evicted: Vec<Eviction>,
  pub held: u64,
  pub over: u64,
  pub rerequests: u64,
  pub dropped: u64,
}

impl Buffer {
  /// `limit` in Gaussians; tile boxes (`tile_min_corners`, `tile_max_corners`) from the dataset catalog; `size` = render
  /// width x height.
  pub fn new(catalog: &serde_json::Value, limit: u64, policy: Policy, score: QualityScore, horizon_s: f64, size: (u32, u32), vb: VisBox) -> Result<Self> {
    let (mn, mx) = tile_boxes(catalog).context("--buffer-mb needs tile boxes")?;
    let n_layers = catalog["n_layers"].as_u64().context("catalog n_layers")? as usize;
    let n = catalog["track_names"].as_array().context("catalog track_names")?.len();
    if mn.len() * n_layers != n {
      anyhow::bail!("catalog: {} tile boxes x {} layers != {} tracks", mn.len(), n_layers, n);
    }
    let centre = mn.iter().zip(&mx).map(|(a, b)| [0.5 * (a[0] + b[0]) as f64, 0.5 * (a[1] + b[1]) as f64, 0.5 * (a[2] + b[2]) as f64]).collect();
    let (mn, mx) = view_boxes(catalog, vb)?;  // the in-view test's boxes; the centres stay the cells'
    let nt = mn.len();
    let (object_energy, track_energy) = match (policy.uses_quality() && score.held(), catalog.get("object_weight")) {
      (false, _) => (vec![], vec![]),
      (true, Some(w)) => {
        let objects: Vec<Vec<f64>> = serde_json::from_value(w.clone()).context("catalog object_weight")?;
        let tracks: Vec<f64> = serde_json::from_value(catalog["track_weight"].clone()).context("catalog track_weight")?;
        let per_object = catalog["gaussians_per_object"].as_u64().filter(|&g| g > 0).context("catalog gaussians_per_object")?;
        let offsets: Vec<u64> = serde_json::from_value(catalog["index_offsets"].clone()).context("catalog index_offsets")?;
        if objects.len() != n || tracks.len() != n || offsets.len() != n + 1 {
          anyhow::bail!("catalog: {} object_weight, {} track_weight, {} index_offsets for {n} tracks", objects.len(), tracks.len(), offsets.len());
        }
        for (i, o) in objects.iter().enumerate() {
          let want = (offsets[i + 1] - offsets[i]).div_ceil(per_object) as usize;
          if o.len() != want {
            anyhow::bail!("catalog: track {i} has {} object_weight entries for {want} objects", o.len());
          }
        }
        (objects, tracks)
      }
      (true, None) => anyhow::bail!("--buffer-quality-score {score:?} needs the catalog's object_weight (client-ranked datasets)"),
    };
    Ok(Buffer {
      limit,
      policy,
      unit: Unit::Track,
      score,
      horizon_s,
      row_bytes: catalog["row_bytes"].as_u64().context("catalog row_bytes")?,
      n_layers,
      size,
      mn,
      mx,
      centre,
      active: vec![false; n],
      held: vec![BTreeMap::new(); n],
      rows: vec![0; n],
      object_energy,
      track_energy,
      held_energy: vec![0.0; n],
      bytes: vec![0; n],
      last_arrival: vec![f64::NEG_INFINITY; n],
      evictions: vec![0; n],
      evicted_at: vec![f64::NEG_INFINITY; n],
      unreported: vec![false; n],
      drop_before: vec![0; n],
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
    })
  }

  /// `--buffer-unit`. `object` scores a track by one object's energy share, so it needs a quality policy with a `_held` score
  /// (the catalog's `object_weight`), one track per tile (a tile keeps its first objects in the order it took), and every
  /// track's objects in falling energy order (the last object held is then the least).
  pub fn set_unit(&mut self, unit: Unit) -> Result<()> {
    if unit == Unit::Object {
      anyhow::ensure!(self.policy.uses_quality() && self.score.held(), "--buffer-unit object needs --buffer-policy quality or visibility-quality with --buffer-quality-score max-held or mean-held");
      anyhow::ensure!(self.n_layers == 1, "--buffer-unit object needs one track per tile; the catalog has {}", self.n_layers);
      if let Some(i) = self.object_energy.iter().position(|e| e.windows(2).any(|w| w[1] > w[0])) {
        anyhow::bail!("--buffer-unit object: the object energies of track {i} rise (catalog object_weight)");
      }
    }
    self.unit = unit;
    Ok(())
  }

  /// The first object of track i that is not held: where a SUBSCRIBE of it starts.
  pub fn next_object(&self, i: usize) -> u64 {
    (0..).find(|o| !self.held[i].contains_key(o)).unwrap()
  }

  /// Bytes of track i's objects before `next_object`: what a SUBSCRIBE from there skips.
  pub fn prefix_bytes(&self, i: usize) -> u64 {
    self.held[i].range(..self.next_object(i)).map(|(_, &(_, bytes))| bytes).sum()
  }

  /// An object of track i arrived at t: kept (true) unless the track is not subscribed now, the object is held, or (policy
  /// none) it would pass the limit.
  pub fn on_object(&mut self, t: f64, i: usize, obj: u64, rows: u64, bytes: u64) -> bool {
    if !self.active[i] || self.held[i].contains_key(&obj) || self.no_room(rows) {
      self.dropped += rows;
      return false;
    }
    self.held[i].insert(obj, (rows, bytes));
    if let Some(e) = self.object_energy.get(i).and_then(|o| o.get(obj as usize)) {
      self.held_energy[i] += e;
    }
    self.rows[i] += rows;
    self.bytes[i] += bytes;
    self.total += rows;
    self.tick_rows += rows;
    self.last_arrival[i] = t;
    true
  }

  /// Server batch: `rows` Gaussians of tile i arrived at t in a batch planned at pose frame `pose_frame`; kept (true)
  /// unless the tile was evicted and the batch is older than the pose object that reported it, or (policy none) the rows
  /// would pass the limit.
  pub fn on_rows(&mut self, t: f64, i: usize, pose_frame: u32, rows: u64) -> bool {
    if self.unreported[i] || pose_frame < self.drop_before[i] || self.no_room(rows) {
      self.dropped += rows;
      return false;
    }
    self.rows[i] += rows;
    self.bytes[i] += rows * self.row_bytes;
    self.total += rows;
    self.tick_rows += rows;
    self.last_arrival[i] = t;
    true
  }

  /// No eviction: `rows` more would pass the limit, so they are not held.
  fn no_room(&self, rows: u64) -> bool {
    self.policy == Policy::NoEviction && self.total + rows > self.limit
  }

  /// The tiles `tick` just evicted wait for the next pose object to report them.
  pub fn hold_until_reported(&mut self, evicted: &[usize]) {
    for &i in evicted {
      self.unreported[i] = true;
    }
  }

  /// Pose object of trace frame `frame` goes out: (buffer full, tiles evicted since the previous one). Batches planned
  /// before the server read this object are dropped for those tiles from now on.
  pub fn take_report(&mut self, frame: u32) -> (bool, Vec<u32>) {
    let mut evicted = vec![];
    for i in 0..self.unreported.len() {
      if self.unreported[i] {
        self.unreported[i] = false;
        self.drop_before[i] = frame;
        evicted.push(i as u32);
      }
    }
    (self.policy != Policy::NoEviction && self.total as f64 >= FULL_SHARE * self.limit as f64, evicted)
  }

  pub fn n_layers(&self) -> usize {
    self.n_layers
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

  /// Gaussians held.
  pub fn held_gaussians(&self) -> u64 {
    self.total
  }

  /// The score of track i as a victim, or (`candidate`) as a track about to be subscribed.
  fn score(&self, i: usize, candidate: bool) -> (f64, f64) {
    let g = i / self.n_layers;
    match self.policy {
      Policy::Lru => (self.last_used[g], self.last_arrival[i]),
      Policy::Lfu => (self.uses[g] as f64, self.last_used[g]),
      Policy::Visibility => (if self.soon[g] { 1.0 } else { 0.0 }, -self.dist[g]),
      Policy::Quality => (self.quality(i, candidate), -(self.rows[i] as f64)),
      Policy::VisibilityQuality if self.soon[g] => (1.0, self.quality(i, candidate)),
      Policy::VisibilityQuality => (0.0, -self.dist[g]),
      Policy::NoEviction => unreachable!("victim() picks none under no eviction"),
    }
  }

  /// q̂ of the track's tile (`QualityScore`), for the `_held` variants times a share of the track's energy. A victim: the share
  /// it holds (`Unit::Track`), or that of the last object it holds, the one it would lose (`Unit::Object`). A candidate: the
  /// share of the object its SUBSCRIBE starts at, which under `Unit::Track` is what it holds after its first object, the value
  /// it has when it first competes as a victim.
  fn quality(&self, i: usize, candidate: bool) -> f64 {
    let q = self.q_future[i / self.n_layers];
    if !self.score.held() {
      return q;
    }
    let object = |o: u64| self.object_energy[i].get(o as usize).copied().unwrap_or(0.0);
    let energy = match self.unit {
      _ if candidate => object(self.next_object(i)),
      Unit::Track => self.held_energy[i],
      Unit::Object => self.held[i].keys().next_back().map_or(0.0, |&o| object(o)),
    };
    q * energy / self.track_energy[i].max(1e-30)
  }

  fn victim(&self, evictable: &[bool]) -> Option<usize> {
    if self.policy == Policy::NoEviction {
      return None;
    }
    (0..self.rows.len())
      .filter(|&i| self.rows[i] > 0 && evictable[i])
      .min_by(|&a, &b| self.score(a, false).partial_cmp(&self.score(b, false)).unwrap_or(std::cmp::Ordering::Equal))
  }

  /// May track i (not subscribed) be subscribed now? Always while the buffer has room; when full only if it scores above
  /// the lowest track held (policy none: never).
  pub fn admit(&self, i: usize, evictable: &[bool]) -> bool {
    if self.now - self.evicted_at[i] < self.horizon_s {
      return false;
    }
    if (self.total as f64) < FULL_SHARE * self.limit as f64 {
      return true;
    }
    if self.policy == Policy::NoEviction {
      return false;
    }
    let (a, b) = match self.victim(evictable) {
      Some(v) => (self.score(i, true), self.score(v, false)),
      None => return true,
    };
    match self.policy {
      Policy::Quality => a.0 > MARGIN * b.0,
      Policy::VisibilityQuality if a.0 == 1.0 && b.0 == 1.0 => a.1 > MARGIN * b.1,
      _ => a > b,
    }
  }

  /// Once per request-loop tick at time t (s) with the viewer's pose and horizontal field of view (rad): update the tile use
  /// counts, evict. `evictable[i]` = track i may be evicted (its subscription is set up). `future_poses` = the poses the
  /// visibility policy looks at (the current pose, then the viewport predictor's poses ahead). `q_future` = per tile q̂, over
  /// the poses of the next horizon (quality policy).
  pub fn tick(&mut self, t: f64, pose: &C2w, fov: f64, evictable: &[bool], future_poses: &[C2w], q_future: Option<&[f64]>) -> Tick {
    self.now = t;
    if let Some(q) = q_future {
      self.q_future.copy_from_slice(q);
    }
    let pose = to_f64(pose);
    let (w, h) = self.size;
    let now = tiles_in_view(&self.mn, &self.mx, &pose, fov, w, h);
    for (g, &v) in now.iter().enumerate() {
      if v {
        self.last_used[g] = t;
        self.uses[g] += 1;
      }
    }
    if self.policy.uses_visibility() {
      let preds: Vec<Mat> = future_poses.iter().skip(1).map(to_f64).collect();
      self.soon = now.clone();
      for p in &preds {
        for (g, v) in tiles_in_view(&self.mn, &self.mx, p, fov, w, h).into_iter().enumerate() {
          self.soon[g] |= v;
        }
      }
      for (g, c) in self.centre.iter().enumerate() {
        self.dist[g] = preds.iter().map(|p| dist3(c, &[p[0][3], p[1][3], p[2][3]])).fold(f64::INFINITY, f64::min);
      }
    }
    let over = self.total.saturating_sub(self.limit);
    let target = self.limit.saturating_sub(self.tick_rows);
    let mut evicted = vec![];
    while self.total > target {
      let Some(i) = self.victim(evictable) else { break };
      // the last object held, when objects are the unit and the tile is in view now or soon; else the whole track
      let per_object = self.unit == Unit::Object && (self.policy == Policy::Quality || self.soon[i / self.n_layers]);
      let (from_object, gaussians, objects) = match self.held[i].keys().next_back().copied().filter(|&o| per_object && o > 0) {
        Some(o) => {
          let (rows, bytes) = self.held[i].remove(&o).unwrap();
          self.rows[i] -= rows;
          self.bytes[i] -= bytes;
          self.held_energy[i] -= self.object_energy[i].get(o as usize).copied().unwrap_or(0.0);
          (o, rows, 1)
        }
        None => {
          let all = (0, self.rows[i], self.held[i].len());
          self.rows[i] = 0;
          self.bytes[i] = 0;
          self.held[i].clear();
          self.held_energy[i] = 0.0;
          all
        }
      };
      self.total -= gaussians;
      self.active[i] = false;
      self.evicted_at[i] = t;
      // one entry per track: a further object of a track joins the track's entry
      match evicted.iter_mut().find(|e: &&mut Eviction| e.track == i) {
        Some(e) => (e.gaussians, e.objects, e.from_object) = (e.gaussians + gaussians, e.objects + objects, from_object),
        None => {
          self.evictions[i] += 1;
          evicted.push(Eviction { track: i, gaussians, objects, from_object });
        }
      }
    }
    let done = Tick { evicted, held: self.total, over, rerequests: self.rerequests, dropped: self.dropped };
    self.tick_rows = 0;
    self.rerequests = 0;
    self.dropped = 0;
    done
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

#[cfg(test)]
mod tests {
  use super::*;

  /// Three tiles of one layer along z: tile 0 at z = -5 (ahead of a camera at the origin looking along -z), tile 1 at
  /// z = +5 (behind), tile 2 at x = +5, z = -5 (off to the right, outside a 60° view).
  fn buffer(policy: Policy, limit: u64) -> Buffer {
    buffer_scored(policy, QualityScore::Max, limit)
  }

  /// Every track: two objects of energy 3 and 1.
  fn buffer_scored(policy: Policy, score: QualityScore, limit: u64) -> Buffer {
    Buffer::new(&catalog(&[3.0, 1.0]), limit, policy, score, 1.0, (1600, 1600), VisBox::Cell).unwrap()
  }

  /// The three tiles' catalog, every track with objects of these energies.
  fn catalog(energies: &[f64]) -> serde_json::Value {
    let track = energies.iter().sum::<f64>();
    serde_json::json!({
      "track_names": ["a", "b", "c"], "n_layers": 1, "row_bytes": 236,
      "object_weight": [energies, energies, energies], "track_weight": [track, track, track], "gaussians_per_object": 100 / energies.len(),
      "tile_min_corners": [[-1.0, -1.0, -6.0], [-1.0, -1.0, 4.0], [20.0, -1.0, -6.0]],
      "tile_max_corners": [[1.0, 1.0, -4.0], [1.0, 1.0, 6.0], [22.0, 1.0, -4.0]],
      "index_offsets": [0, 100, 200, 300],
    })
  }

  /// Objects as the unit of eviction; every track: four objects of energy 4, 3, 2, 1 (shares 0.4 to 0.1), q̂ times the held share as the score.
  fn per_object(policy: Policy, limit: u64) -> Buffer {
    let mut b = Buffer::new(&catalog(&[4.0, 3.0, 2.0, 1.0]), limit, policy, QualityScore::MeanHeld, 1.0, (1600, 1600), VisBox::Cell).unwrap();
    b.set_unit(Unit::Object).unwrap();
    b
  }

  fn pose(x: f32, z: f32) -> [[f32; 4]; 4] {
    [[1., 0., 0., x], [0., 1., 0., 0.], [0., 0., 1., z], [0., 0., 0., 1.]]
  }

  /// A camera path, seen with a field of view of 1.0 rad (~57°).
  fn trace(frames: Vec<C2w>) -> Vec<C2w> {
    frames
  }

  /// A tick at the pose of trace frame `frame`; the tracks it evicted.
  fn tick(b: &mut Buffer, t: f64, frame: usize, trace: &[C2w], evictable: &[bool], future_poses: &[C2w], q_future: Option<&[f64]>) -> Vec<usize> {
    b.tick(t, &trace[frame.min(trace.len() - 1)], 1.0, evictable, future_poses, q_future).evicted.iter().map(|e| e.track).collect()
  }

  fn fill(b: &mut Buffer, t: f64, i: usize, objs: u64) {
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
    assert_eq!(tick(&mut b, 0.3, 0, &tr, &ALL, &[], None), vec![1, 2, 0]);
  }

  #[test]
  fn lru_order_and_rerequest() {
    let mut b = buffer(Policy::Lru, 30);
    let tr = trace(vec![pose(0., 0.)]);
    fill(&mut b, 0.0, 1, 1);
    fill(&mut b, 0.1, 2, 1);
    fill(&mut b, 0.2, 0, 1);
    tick(&mut b, 0.3, 0, &tr, &ALL, &[], None); // headroom 30 → target 0: all evicted
    assert_eq!(b.held_gaussians(), 0);
    // second round: steady state, nothing arrived during the tick before
    fill(&mut b, 0.4, 1, 2);
    fill(&mut b, 0.5, 2, 1);
    fill(&mut b, 0.6, 0, 1);
    b.tick_rows = 0;
    // 40 held, limit 30: tile 1 (never in view, oldest arrival) goes
    assert_eq!(tick(&mut b, 0.7, 0, &tr, &ALL, &[], None), vec![1]);
    assert_eq!(b.held_gaussians(), 20);
    b.on_subscribe(1);
    assert_eq!(b.rerequests, 1);
  }

  #[test]
  fn no_eviction_keeps_what_it_holds_and_drops_what_no_longer_fits() {
    let mut b = buffer(Policy::NoEviction, 25);
    let tr = trace(vec![pose(0., 0.)]);
    fill(&mut b, 0.0, 1, 2); // 20 held
    b.on_subscribe(0);
    assert!(!b.on_object(0.1, 0, 0, 10, 100)); // 30 > 25: dropped, not held
    assert!(b.on_object(0.1, 0, 1, 5, 50)); // 25 fits
    assert_eq!(tick(&mut b, 0.2, 0, &tr, &ALL, &[], None), Vec::<usize>::new());
    assert_eq!(b.held_gaussians(), 25);
    assert!(!b.admit(2, &ALL)); // full: no new track
    assert!(!b.on_rows(0.3, 2, 0, 1)); // server batches too
    assert!(!b.take_report(0).0, "the selector is never told the buffer is full");
  }

  #[test]
  fn lfu_keeps_the_tile_seen_most_often() {
    let mut b = buffer(Policy::Lfu, 20);
    // camera looks at tile 2 for one tick, then at tile 0 for three
    let tr = trace(vec![pose(21., 0.), pose(0., 0.)]);
    fill(&mut b, 0.0, 0, 1);
    fill(&mut b, 0.0, 2, 1);
    b.tick_rows = 0;
    tick(&mut b, 0.1, 0, &tr, &ALL, &[], None);
    for k in 0..3 {
      tick(&mut b, 0.2 + k as f64 * 0.1, 1, &tr, &ALL, &[], None);
    }
    fill(&mut b, 0.6, 1, 1); // 30 > 20
    b.tick_rows = 0;
    // uses: tile 0 = 3, tile 2 = 1, tile 1 = 0 → 1 goes; then 30 - 10 = 20 ≤ 20 stops
    assert_eq!(tick(&mut b, 0.7, 1, &tr, &ALL, &[], None), vec![1]);
    fill(&mut b, 0.8, 1, 2); // 40: tile 1 (0 uses, 20) alone brings it to 20
    b.tick_rows = 0;
    assert_eq!(tick(&mut b, 0.9, 1, &tr, &ALL, &[], None), vec![1]);
    fill(&mut b, 1.0, 1, 1); // 30: tile 1 again
    fill(&mut b, 1.0, 1, 0);
    b.tick_rows = 0;
    b.limit = 10;
    assert_eq!(tick(&mut b, 1.1, 1, &tr, &ALL, &[], None), vec![1, 2]); // then tile 2 (1 use) before tile 0 (5 uses)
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
    // tile 1 (behind, never soon) goes; tiles 0 (in view now) and 2 (in view ~1 s ahead) stay. The poses ahead are the linear
    // viewport predictor's at 0.25, 0.5, 0.75 and 1 s: 30 units/s along +x
    assert_eq!(tick(&mut b, 0.5, 7, &tr, &ALL, &[pose(0., 0.), pose(7.5, 0.), pose(15., 0.), pose(22.5, 0.), pose(30., 0.)], None), vec![1]);
    assert!(b.soon[0] && b.soon[2] && !b.soon[1]);
  }

  #[test]
  fn visibility_quality_evicts_the_unseen_farthest_then_least_quality() {
    let mut b = buffer(Policy::VisibilityQuality, 25);
    let tr = trace(vec![pose(0., 0.)]); // tile 0 in view, tiles 1 and 2 not
    fill(&mut b, 0.0, 0, 1);
    fill(&mut b, 0.0, 1, 1);
    fill(&mut b, 0.0, 2, 1); // 30 held
    b.tick_rows = 0;
    // tile 0 has the least q̂ but is in view: an unseen tile goes first, the farther of 1 and 2
    let ev = tick(&mut b, 0.5, 0, &tr, &ALL, &[pose(0., 0.); 5], Some(&[0.1, 5.0, 5.0]));
    assert_eq!(ev.len(), 1);
    assert!(ev[0] != 0 && b.dist[ev[0]] >= b.dist[3 - ev[0]]);
  }

  #[test]
  fn visibility_quality_among_tiles_in_view_evicts_the_least_quality() {
    let mut b = buffer(Policy::VisibilityQuality, 15);
    fill(&mut b, 0.0, 0, 2); // tile 0: 20 Gaussians held
    b.tick_rows = 0;
    b.soon = vec![true; 3]; // every tile in view soon: the quality tier decides
    b.q_future = vec![1.0, 0.0, 0.0];
    assert_eq!(b.score(0, false), (1.0, 1.0)); // not divided by the 20 Gaussians held
    fill(&mut b, 0.0, 1, 1); // tile 1: 10 held at q̂ 3.0 beats tile 0's 1.0
    b.q_future = vec![1.0, 3.0, 0.0];
    assert_eq!(b.victim(&ALL), Some(0));
  }

  #[test]
  fn admission_when_full() {
    let mut b = buffer(Policy::Lru, 20);
    let tr = trace(vec![pose(0., 0.)]);
    fill(&mut b, 0.0, 1, 1);
    fill(&mut b, 0.0, 2, 1);
    b.tick_rows = 0;
    tick(&mut b, 0.1, 0, &tr, &ALL, &[], None); // full, nothing evicted (20 ≤ 20)
    assert!(b.admit(0, &ALL)); // tile 0 in view now: beats the lowest held
    let mut c = buffer(Policy::Lru, 20);
    fill(&mut c, 0.0, 0, 1);
    fill(&mut c, 0.0, 2, 1);
    c.tick_rows = 0;
    tick(&mut c, 0.1, 0, &tr, &ALL, &[], None);
    assert!(!c.admit(1, &ALL)); // tile 1 never in view: would be the next victim
  }

  #[test]
  fn evicted_track_is_not_requested_again_at_once_under_any_policy() {
    for policy in [Policy::Lru, Policy::Lfu, Policy::Visibility, Policy::VisibilityQuality] {
      let mut b = buffer(policy, 25);
      let tr = trace(vec![pose(0., 0.)]);
      fill(&mut b, 0.0, 1, 1);
      fill(&mut b, 0.0, 2, 1);
      fill(&mut b, 0.0, 0, 1);
      b.tick_rows = 0;
      let evicted = tick(&mut b, 0.5, 0, &tr, &ALL, &[], None);
      assert_eq!(evicted.len(), 1);
      assert!(!b.admit(evicted[0], &ALL)); // the evicted track made room: without the cooldown it would be back next tick
    }
  }

  #[test]
  fn quality_evicts_least_quality_with_cooldown() {
    let mut b = buffer(Policy::Quality, 25);
    let tr = trace(vec![pose(0., 0.)]);
    fill(&mut b, 0.0, 0, 1);
    fill(&mut b, 0.0, 1, 1);
    fill(&mut b, 0.0, 2, 2); // 40 held: q̂ 0.0, 5.0, 1.0
    b.tick_rows = 0;
    assert_eq!(tick(&mut b, 0.5, 0, &tr, &ALL, &[], Some(&[0.0, 5.0, 1.0])), vec![0, 2]);
    assert!(!b.admit(0, &ALL)); // evicted 0 s ago: stays out for the horizon (1 s)
    tick(&mut b, 1.6, 0, &tr, &ALL, &[], Some(&[0.0, 5.0, 1.0]));
    assert!(b.admit(0, &ALL)); // 10 of 25 held: not full
  }

  #[test]
  fn quality_admission_needs_a_margin_when_full() {
    let mut b = buffer(Policy::Quality, 20);
    let tr = trace(vec![pose(0., 0.)]);
    fill(&mut b, 0.0, 0, 1);
    fill(&mut b, 0.0, 1, 1); // 20 held = full
    b.tick_rows = 0;
    // victim: track 0 at q̂ 1.0 (not per Gaussian: tile 2 has 100 in all, tile 0 holds 10); candidate 2 needs more than 1.25
    tick(&mut b, 0.1, 0, &tr, &ALL, &[], Some(&[1.0, 3.0, 1.3]));
    assert!(b.admit(2, &ALL));
    tick(&mut b, 0.2, 0, &tr, &ALL, &[], Some(&[1.0, 3.0, 1.2]));
    assert!(!b.admit(2, &ALL));
  }

  /// Tracks 0 and 1 have q̂ 2.0; track 0 holds the object of energy 3 (3 / 4 of the track), track 1 both objects. The
  /// victim among equal q̂ is the one with more Gaussians held (track 1); with the energy share it is track 0.
  #[test]
  fn held_energy_share_scales_quality() {
    for (score, victim, q0, q2) in [(QualityScore::Max, 1, 2.0, 5.0), (QualityScore::MaxHeld, 0, 1.5, 3.75)] {
      let mut b = buffer_scored(Policy::Quality, score, 20);
      fill(&mut b, 0.0, 0, 1);
      fill(&mut b, 0.0, 1, 2);
      b.q_future = vec![2.0, 2.0, 5.0];
      assert_eq!((b.victim(&ALL), b.quality(0, false), b.quality(2, true)), (Some(victim), q0, q2)); // track 2, not held: scored with its first object's share (3 / 4)
    }
    let mut b = buffer_scored(Policy::Quality, QualityScore::MeanHeld, 20);
    fill(&mut b, 0.0, 0, 1);
    b.q_future = vec![2.0, 0.0, 0.0];
    assert_eq!(b.quality(0, false), 1.5);
    b.tick_rows = 0;
    tick(&mut b, 0.1, 0, &trace(vec![pose(0., 0.)]), &ALL, &[], Some(&[2.0, 0.0, 0.0]));
    fill(&mut b, 0.2, 1, 3); // 30 > 20: track 0 (1.5) is evicted, its held energy with it
    b.tick_rows = 0;
    tick(&mut b, 0.3, 0, &trace(vec![pose(0., 0.)]), &ALL, &[], Some(&[2.0, 2.0, 0.0]));
    assert_eq!(b.held_energy[0], 0.0);
  }

  /// A candidate is scored with the energy share it holds after its first object: when the margin admits it, it is not the next
  /// victim once that object is in (scored with share 1 it was admitted, became the victim, was evicted and admitted again).
  #[test]
  fn admitted_candidate_is_not_the_victim_after_its_first_object() {
    for q2 in [1.0, 1.3, 1.6, 1.7, 2.0, 5.0] {
      let mut b = buffer_scored(Policy::Quality, QualityScore::MaxHeld, 40);
      fill(&mut b, 0.0, 0, 2);
      fill(&mut b, 0.0, 1, 2); // 40 held = full, shares 1, q̂ 1.0
      b.q_future = vec![1.0, 1.0, q2];
      let admitted = b.admit(2, &ALL);
      assert_eq!(admitted, 0.75 * q2 > 1.25, "q̂ {q2}");
      if admitted {
        b.on_subscribe(2);
        assert!(b.on_object(0.1, 2, 0, 10, 100));
        assert!(b.victim(&ALL) != Some(2), "q̂ {q2}");
        b.tick_rows = 0;
        let ev = tick(&mut b, 0.2, 0, &trace(vec![pose(0., 0.)]), &ALL, &[], Some(&[1.0, 1.0, q2]));
        assert!(!ev.contains(&2), "q̂ {q2}: {ev:?}");
      }
    }
  }

  #[test]
  fn held_variants_check_the_catalogs_object_weight_against_its_tracks() {
    let cat = |ow: serde_json::Value| serde_json::json!({
      "track_names": ["a", "b"], "n_layers": 1, "row_bytes": 236, "gaussians_per_object": 10, "index_offsets": [0, 25, 30],
      "tile_min_corners": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], "tile_max_corners": [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
      "object_weight": ow, "track_weight": [1.0, 1.0],
    });
    let new = |c| Buffer::new(&c, 10, Policy::Quality, QualityScore::MaxHeld, 1.0, (16, 16), VisBox::Cell);
    assert!(new(cat(serde_json::json!([[1.0, 1.0, 1.0], [1.0]]))).is_ok()); // 25 -> 3 objects, 5 -> 1
    assert!(new(cat(serde_json::json!([[1.0, 1.0], [1.0]]))).is_err()); // track 0: 2 entries for 3 objects
    assert!(new(cat(serde_json::json!([[1.0, 1.0, 1.0]]))).is_err()); // one track missing
  }

  #[test]
  fn held_variants_need_the_catalogs_object_weight() {
    let cat = serde_json::json!({
      "track_names": ["a"], "n_layers": 1, "row_bytes": 236, "tile_min_corners": [[0.0, 0.0, 0.0]], "tile_max_corners": [[1.0, 1.0, 1.0]], "index_offsets": [0, 10],
    });
    assert!(Buffer::new(&cat, 10, Policy::Quality, QualityScore::MaxHeld, 1.0, (16, 16), VisBox::Cell).is_err());
    assert!(Buffer::new(&cat, 10, Policy::Quality, QualityScore::Mean, 1.0, (16, 16), VisBox::Cell).is_ok());
  }

  #[test]
  fn server_batches_are_counted_per_tile_and_evicted_whole() {
    let mut b = buffer(Policy::Lru, 25);
    let tr = trace(vec![pose(0., 0.)]);
    assert!(b.on_rows(0.0, 1, 0, 10)); // behind
    assert!(b.on_rows(0.0, 2, 0, 10)); // off to the side
    assert!(b.on_rows(0.0, 0, 0, 10)); // ahead
    assert_eq!((b.held_gaussians(), b.bytes_held(0)), (30, 10 * 236));
    // 30 held and 30 arrived this tick: all go, in score order
    let ev = tick(&mut b, 0.3, 0, &tr, &ALL, &[], None);
    assert_eq!(ev, vec![1, 2, 0]);
    assert_eq!(b.held_gaussians(), 0);
  }

  #[test]
  fn batch_planned_before_the_report_is_dropped_for_the_evicted_tile_only() {
    let mut b = buffer(Policy::Lru, 5);
    let tr = trace(vec![pose(0., 0.)]);
    assert!(b.on_rows(0.0, 1, 3, 10));
    b.tick_rows = 0;
    let ev = tick(&mut b, 0.1, 0, &tr, &ALL, &[], None);
    assert_eq!(ev, vec![1]);
    b.hold_until_reported(&ev);
    assert!(!b.on_rows(0.2, 1, 4, 10)); // evicted, pose object not out yet
    assert_eq!(b.take_report(5), (false, vec![1]));
    assert!(!b.on_rows(0.3, 1, 4, 10)); // chosen before the server read frame 5
    assert!(b.on_rows(0.3, 0, 4, 2)); // another tile is unaffected
    assert!(b.on_rows(0.4, 1, 5, 4)); // chosen after: kept
    assert!(b.take_report(6).1.is_empty());
    assert_eq!(b.bytes_held(1), 4 * 236);
  }

  #[test]
  fn report_says_full_from_95_percent() {
    let mut b = buffer(Policy::Lru, 100);
    b.on_rows(0.0, 0, 0, 94);
    assert!(!b.take_report(0).0);
    b.on_rows(0.0, 0, 0, 1);
    assert!(b.take_report(1).0);
  }

  /// Tracks 0 (q̂ 1) and 1 (q̂ 3) hold all four objects, 20 Gaussians over the limit. Object scores: track 0's last 0.1, then
  /// 0.2; track 1's last 0.3. Track 0 loses its last two objects and keeps its first two; whole tracks, it would lose all four.
  #[test]
  fn per_object_the_last_object_of_the_least_track_goes_and_its_head_stays() {
    let mut b = per_object(Policy::Quality, 60);
    fill(&mut b, 0.0, 0, 4);
    fill(&mut b, 0.0, 1, 4);
    b.tick_rows = 0;
    let q = [1.0, 3.0, 0.0];
    assert_eq!(b.tick(0.5, &pose(0., 0.), 1.0, &ALL, &[], Some(&q)).evicted, vec![Eviction { track: 0, gaussians: 20, objects: 2, from_object: 2 }]);
    assert_eq!((b.held_gaussians(), b.bytes_held(0), b.next_object(0), b.next_object(1)), (60, 200, 2, 4));
    // unsubscribed: what is still in flight is dropped, and it stays out for the horizon
    assert!(!b.on_object(0.6, 0, 2, 10, 100));
    assert!(!b.admit(0, &ALL));
    // subscribed again, from object 2: the head is not counted twice
    b.on_subscribe(0);
    // an object of the stream before, still in flight, lands first: held with a gap, and the SUBSCRIBE from object 2 skips only the two before it
    assert!(b.on_object(1.9, 0, 3, 10, 100));
    assert_eq!((b.next_object(0), b.prefix_bytes(0), b.bytes_held(0)), (2, 200, 300));
    assert!(!b.on_object(2.0, 0, 1, 10, 100) && b.on_object(2.0, 0, 2, 10, 100));
    assert_eq!((b.next_object(0), b.prefix_bytes(0)), (4, 400));
  }

  /// Full buffer, track 0 holds its first two objects, track 1 all four at q̂ 3 (last object 0.3). Track 0 comes back only when
  /// its next object (share 0.2) scores 25 % above 0.3.
  #[test]
  fn per_object_a_track_is_admitted_by_the_object_it_would_get_next() {
    let mut b = per_object(Policy::Quality, 60);
    fill(&mut b, 0.0, 0, 2);
    fill(&mut b, 0.0, 1, 4);
    b.active[0] = false;
    b.q_future = vec![1.8, 3.0, 0.0]; // 0.36: above the lowest object held, not by the margin
    assert!(!b.admit(0, &ALL));
    b.q_future = vec![2.0, 3.0, 0.0]; // 0.4 > 1.25 x 0.3
    assert!(b.admit(0, &ALL));
  }

  /// Visibility first: a tile out of view now and soon goes whole (track 2), then a tile in view loses only its last object.
  #[test]
  fn per_object_a_tile_out_of_view_goes_whole() {
    let mut b = per_object(Policy::VisibilityQuality, 60);
    fill(&mut b, 0.0, 0, 4);
    fill(&mut b, 0.0, 2, 3);
    b.tick_rows = 0;
    let (q, here) = ([1.0, 1.0, 1.0], [pose(0., 0.); 5]);
    assert_eq!(b.tick(0.5, &here[0], 1.0, &ALL, &here, Some(&q)).evicted, vec![Eviction { track: 2, gaussians: 30, objects: 3, from_object: 0 }]);
    b.limit = 30;
    assert_eq!(b.tick(0.7, &here[0], 1.0, &ALL, &here, Some(&q)).evicted, vec![Eviction { track: 0, gaussians: 10, objects: 1, from_object: 3 }]);
  }

  #[test]
  fn per_object_needs_a_held_quality_score_and_falling_object_energies() {
    let new = |energies: &[f64], policy, score| Buffer::new(&catalog(energies), 10, policy, score, 1.0, (16, 16), VisBox::Cell).unwrap().set_unit(Unit::Object);
    assert!(new(&[2.0, 2.0, 1.0, 1.0], Policy::VisibilityQuality, QualityScore::MaxHeld).is_ok());
    assert!(new(&[2.0, 1.0], Policy::Lru, QualityScore::MaxHeld).is_err());
    assert!(new(&[2.0, 1.0], Policy::Quality, QualityScore::Mean).is_err());
    assert!(new(&[1.0, 2.0], Policy::Quality, QualityScore::MeanHeld).is_err());
  }

  #[test]
  fn not_evictable_tracks_stay() {
    let mut b = buffer(Policy::Lru, 5);
    let tr = trace(vec![pose(0., 0.)]);
    fill(&mut b, 0.0, 1, 1);
    b.tick_rows = 0;
    assert!(tick(&mut b, 0.1, 0, &tr, &[true, false, true], &[], None).is_empty());
  }
}
