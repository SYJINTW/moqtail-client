//! What the browser runs each frame: the tile quality model at the live pose, `Delivery` priorities, the request decisions.
//! A cap on open requests when the page sets one (`set_max_requests`); a client buffer when the page sets one (`set_buffer`: ours,
//! eviction per MoQ object by the tile quality model at the live pose and the viewport predictor's poses up to
//! `BUFFER_HORIZON_S` ahead, as the Rust client's buffer). The Rust client runs the same steps in
//! `policy/client_ranked.rs` `tick`, `got` read
//! twice (before and after the tick's SUBSCRIBE_OKs; here once for both), and ranks with `TileModel::plan(frame)` when it is not
//! predicting.

use crate::buffer::{Buffer, Eviction, Policy, Unit};
use crate::delivery::{Catalog, Delivery, delivery_priorities};
use crate::requests::{Action, Ranking, Requests};
use crate::tile_model::{QualityScore, TileModel, Trace, VisBox};
use anyhow::{Result, bail};
use predictors::viewport::PosePredictor;

pub struct Ranker {
  model: TileModel,
  cat: Catalog,
  size: Vec<u64>,
  delivery: Delivery,
  requests: Requests,
  cat_json: serde_json::Value,
  view: (u32, u32),
  fov_x: f64,
  vb: VisBox,
  buffer: Option<Buffer>,
  /// SUBSCRIBE_OK arrived and the track was not evicted since
  subs: Vec<bool>,
  /// bytes of the first objects a track's SUBSCRIBE in flight skips (held when it was sent)
  skipped: Vec<u64>,
  /// most requests open at once (asked and not whole); the track count = no limit
  max_requests: usize,
  /// the live poses so far, for the buffer's predicted ones
  poses: PosePredictor,
}

/// Look-ahead of the buffer's predicted poses, s: `config/gsmoqt.yaml` `buffer.client_horizon_s`, the Rust client's
/// `--buffer-horizon-s`.
const BUFFER_HORIZON_S: f64 = 1.0;

/// Ours' buffer valuation (`edge/methods.py` single_order): q̂ of the tile times the share of its energy held.
const SCORE: QualityScore = QualityScore::MeanHeld;

impl Ranker {
  /// `catalog_json`: the dataset's catalog.json; `spec_json`, `model_txt`: its `tile_model_online.json` (or `_extent.json`) and the LightGBM text file that
  /// names; `width`, `height`, `fov_x`: the viewer's image and horizontal field of view (they replace the spec's image size and the
  /// trace). `delivery`: `Rank` or `Share`. `vb`: the boxes of the in-view test, those the model was trained on (`Extent` with
  /// `tile_model_online_extent.json`; a spec that names other boxes is refused).
  pub fn new(
    catalog_json: &str, spec_json: &str, model_txt: &str, width: u32, height: u32, fov_x: f64, delivery: Delivery, vb: VisBox,
  ) -> Result<Self> {
    if !matches!(delivery, Delivery::Rank | Delivery::Share) {
      bail!("{delivery:?}: only rank and share");
    }
    let cat_json: serde_json::Value = serde_json::from_str(catalog_json)?;
    let mut spec: serde_json::Value = serde_json::from_str(spec_json)?;
    spec["width"] = width.into();
    spec["height"] = height.into();
    let model = TileModel::new(spec, model_txt, &cat_json, Trace { camera_angle_x: fov_x, frames: vec![] }, vb)?;
    let cat: Catalog = serde_json::from_value(cat_json.clone())?;
    let n = cat.track_names.len();
    let size = cat.sizes();
    let requests = Requests::new(cat.groups.len(), n, cat.n_layers);
    Ok(Self { model, cat, size, delivery, requests, cat_json, view: (width, height), fov_x, vb, buffer: None, subs: vec![false; n], skipped: vec![0; n], max_requests: n, poses: PosePredictor::new() })
  }

  /// At most `n` requests open at once, the most urgent tracks first (the Rust client's `--max-subscribed`): a browser lets the
  /// relay hold about 100 streams open at once, and a SUBSCRIBE's stream stays open until the page ends it.
  pub fn set_max_requests(&mut self, n: usize) {
    self.max_requests = n;
  }

  /// A limit on what the page holds, in MB of decoded Gaussians (the catalog's `row_bytes` each, as `--buffer-mb`), replaced as
  /// ours does: one MoQ object at a time, the last one of the track the tile quality model values least.
  pub fn set_buffer(&mut self, mb: f64) -> Result<()> {
    let row_bytes = self.cat_json["row_bytes"].as_f64().unwrap_or(236.0);
    let mut b = Buffer::new(&self.cat_json, (mb * 1e6 / row_bytes) as u64, Policy::Quality, SCORE, 1.0, self.view, self.vb)?;
    b.set_unit(Unit::Object)?;
    self.buffer = Some(b);
    Ok(())
  }

  /// An object of `track` arrived at `t` s with `rows` Gaussians in `bytes`: false = the page drops it (the track is not
  /// requested now, or the object is held).
  pub fn object(&mut self, t: f64, track: usize, object: u64, rows: u64, bytes: u64) -> bool {
    self.buffer.as_mut().is_none_or(|b| b.on_object(t, track, object, rows, bytes))
  }

  fn evictable(&self) -> Vec<bool> {
    self.subs.iter().zip(self.requests.asked()).map(|(&s, &asked)| s || !asked).collect()
  }

  /// The viewer's pose at `t` s, for the viewport predictor (also taken by `evict`; a time not after the last is ignored).
  pub fn see(&mut self, t: f64, c2w: &[[f64; 4]; 4]) {
    self.poses.push(t, &c2w.map(|r| r.map(|v| v as f32)));
  }

  /// The buffer's step at `t` s and pose `c2w`, before `tick`: what the page removes (objects `from_object` on of each track) and
  /// whose SUBSCRIBE it ends. Nothing without a buffer.
  pub fn evict(&mut self, t: f64, c2w: &[[f64; 4]; 4]) -> Vec<Eviction> {
    let evictable = self.evictable();
    let Some(b) = &mut self.buffer else { return vec![] };
    let pose = c2w.map(|r| r.map(|v| v as f32));
    self.poses.push(t, &pose);
    let poses = self.poses.ahead(t, &pose, BUFFER_HORIZON_S);
    let q = self.model.quality(&poses, SCORE, true);
    let evicted = b.tick(t, &pose, self.fov_x, &evictable, &poses, Some(&q)).evicted;
    for e in &evicted {
      self.subs[e.track] = false;
      self.requests.evicted(e.track);
    }
    evicted
  }

  /// The request of `track` was refused, or ended short of the track's last object: the track counts as not asked, so it
  /// holds no request slot and is asked again. (A request never answered is not seen here: the page only counts it.)
  pub fn failed(&mut self, track: usize) {
    self.requests.evicted(track);
  }

  /// The object a SUBSCRIBE of `track` sent now starts at: the first one not held.
  pub fn first_object(&mut self, track: usize) -> u64 {
    let Some(b) = &self.buffer else { return 0 };
    self.skipped[track] = b.prefix_bytes(track);
    b.next_object(track)
  }

  pub fn n_tracks(&self) -> usize {
    self.cat.track_names.len()
  }

  /// SUBSCRIBE_OK arrived for `track`, asked with `prio`.
  pub fn subscribed(&mut self, track: usize, prio: u8) {
    self.requests.subscribed(track, prio);
    self.subs[track] = true;
  }

  /// The actions at camera-to-world pose `c2w` (trace row order, NeRF) with `got[i]` bytes received on track i (with a buffer:
  /// the bytes it holds of the track, as the Rust client's `received`).
  pub fn tick(&mut self, c2w: &[[f64; 4]; 4], got: &[u64]) -> Vec<Action> {
    let held: Option<Vec<u64>> = self.buffer.as_ref().map(|b| {
      let asked = self.requests.asked();
      (0..self.subs.len()).map(|i| if self.subs[i] { b.bytes_held(i) } else if asked[i] { self.skipped[i] } else { b.prefix_bytes(i) }).collect()
    });
    let got = held.as_deref().unwrap_or(got);
    let evictable = self.evictable();
    let plan = self.model.plan_at(c2w);
    let track = self.requests.tracks(&plan.dir);
    let delivery = match self.delivery {
      Delivery::Rank => None,
      mode => Some(delivery_priorities(mode, 0, &plan.q, &self.cat, &self.size, &track, got, self.requests.asked(), &[])),
    };
    let ranking = Ranking { prio: &plan.prio, dir: &plan.dir, delivery: delivery.as_deref() };
    let (n, buffer) = (self.max_requests, &mut self.buffer);
    // the buffer books a track it admits before the next one is looked at
    let admit = |i: usize| buffer.as_mut().is_none_or(|b| b.admit(i, &evictable) && {
      b.on_subscribe(i);
      true
    });
    self.requests.tick(Some(&ranking), |_| unreachable!("a ranking is given"), &self.size, got, n, admit)
  }
}
