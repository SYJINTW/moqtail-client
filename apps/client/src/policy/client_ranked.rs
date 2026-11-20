//! Client-ranked delivery (`-c moqsplat-view`: MoQSplat, single-order, canonical-D, tile-based, LTS-like): the client
//! ranks tiles and asks the server for tracks. The group priority loop. No rendering; quality is rendered offline.
//!
//! - catalog (`--catalog`): one track `tile_g_0_0_L` per (group g, layer L)
//! - every `--loop-ms`, per group, at the current pose (MoQSplat Eq. 1):
//!   ΔP = W_d · max(0, 1 − min(D, D_max) / D_max) + W_a · max(0, cos θ)
//!   D = distance camera → group centroid, θ = angle between view direction and the direction to the centroid.
//!   Subscriber priority = round(255 · (1 − ΔP / (W_d + W_a))) (0 = most urgent).
//! - missing track: SUBSCRIBE; downloading: REQUEST_UPDATE when the priority changed; complete: nothing
//! - `--guard`: subscribe every track once and hold, so the relay caches all of it before viewers join
//! - tells the core each answered SUBSCRIBE for `subscribes.csv`; writes `tracks.csv`, `priorities.csv` (priority in force per downloading track per tick), `loop_ms.csv` (compute time of each tick: ranking, priorities, whole tick), `q_hat.csv`
//!   to `--save-frame-dir`, and its `client.json` keys (delivery mode, known rate; the core writes the file)
//! - an evicted track is unsubscribed and may be requested again; `--delivery whole`: LTS-like whole tiles (whole_tile.rs)

use crate::arrivals::Units;
use crate::cli::{Delivery, TileModelSource};
use crate::client_core::{Ctx, Decoder, DeliveryPolicy, Flow};
use crate::buffer::QualityScore;
use crate::tile_model::{Plan, TileModel, VisibilityDistance, tile_boxes, tiles_in_view};
use crate::whole_tile::WholeTile;
use anyhow::Result;
use moqtail::model::common::location::Location;
use moqtail::model::common::tuple::{Tuple, TupleField};
use moqtail::model::control::constant::GroupOrder;
use moqtail::model::control::control_message::ControlMessage;
use moqtail::model::control::request_update::RequestUpdate;
use moqtail::model::control::subscribe::Subscribe;
use moqtail::model::data::object::Object;
use moqtail::model::error::StreamResetCode;
use moqtail::model::parameter::message_parameter::MessageParameter;
use moqtail::transport::control_stream_handler::{ControlStreamHandler, SubscribeError};
use predictors::viewport::C2w;
use serde::Deserialize;
use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;
use tokio::sync::mpsc;
use tracing::info;

pub struct ClientRankedConfig {
  pub catalog: String,
  pub namespace: String,
  pub w_d: f64,
  pub w_a: f64,
  pub d_max: f64,
  pub priorities: String,
  pub delivery: Delivery,
  pub window: usize,
  pub max_subscribed: usize,
  pub ramp_start: usize,
  pub ramp_step: usize,
  pub tile_model: TileModelSource,
  pub buffer_policy: crate::buffer::Policy,
  pub tile_quality_dir: Option<String>,
  pub width: u32,
  pub height: u32,
  pub trace: Option<String>,
  pub guard: bool,
}

/// Per-frame tile priorities and the layer (one order of the tile) to take (`data/make_tile_orders.py`).
#[derive(Deserialize)]
struct Priorities {
  prio: Vec<Vec<u8>>,
  dir: Vec<Vec<usize>>,
  /// q̂_k per frame and tile; needed by --delivery share / window
  #[serde(default)]
  q: Vec<Vec<f64>>,
}

#[derive(Deserialize, Clone)]
struct Group {
  centroid: [f64; 3],
}

#[derive(Deserialize, Clone)]
struct Catalog {
  track_names: Vec<String>,
  groups: Vec<Group>,
  n_layers: usize,
  row_bytes: u64,
  header_bytes: Vec<u64>,
  index_offsets: Vec<u64>,
  #[serde(default)]
  gaussians_per_object: u64,
  /// Per track: the weight of each object and of the whole track
  #[serde(default)]
  object_weight: Vec<Vec<f64>>,
  #[serde(default)]
  track_weight: Vec<f64>,
  /// SPZ-coded dataset: bytes per track, and per track the cumulative bytes at the end of each object. Empty = raw rows.
  #[serde(default)]
  coded_bytes: Vec<u64>,
  #[serde(default)]
  object_end_bytes: Vec<Vec<u64>>,
}

impl Catalog {
  /// Total bytes of track i on the wire.
  fn track_bytes(&self, i: usize) -> u64 {
    match self.coded_bytes.get(i) {
      Some(&b) => b,
      None => self.header_bytes[i] + (self.index_offsets[i + 1] - self.index_offsets[i]) * self.row_bytes,
    }
  }

  /// Gaussians in object `obj` of track i, whose payload is `len` bytes.
  fn rows_in_object(&self, i: usize, obj: u64, len: u64) -> u64 {
    if self.coded_bytes.get(i).is_some() {
      let total = self.index_offsets[i + 1] - self.index_offsets[i];
      self.gaussians_per_object.min(total.saturating_sub(obj * self.gaussians_per_object))
    } else {
      let header = if obj == 0 { self.header_bytes[i] } else { 0 };
      len.saturating_sub(header) / self.row_bytes
    }
  }

  /// Gaussians of track i received completely after `got` bytes.
  fn rows_received(&self, i: usize, got: u64) -> u64 {
    match self.object_end_bytes.get(i) {
      Some(ends) => (ends.partition_point(|&e| e <= got) as u64 * self.gaussians_per_object)
        .min(self.index_offsets[i + 1] - self.index_offsets[i]), // the last object is short
      None => got.saturating_sub(self.header_bytes[i]) / self.row_bytes,
    }
  }
}

/// MoQ priority per track for --delivery (None = not requested now). `track[g]` = the track taken for tile g,
/// `got[i]` = bytes received on track i, `asked[i]` = SUBSCRIBE sent.
/// `in_view[g]` (tile g in view; `--delivery weight`, which has no q̂ to hold out-of-view tiles back): out-of-view tiles go last.
fn delivery_priorities(
  mode: Delivery, window: usize, q: &[f64], cat: &Catalog, size: &[u64], track: &[usize], got: &[u64], asked: &[bool], in_view: &[bool],
) -> Vec<Option<u8>> {
  let n = cat.track_names.len();
  let mut out = vec![None; n];
  let open: Vec<usize> = track.iter().copied().filter(|&i| got[i] < size[i]).collect();
  let rank_to_prio = |vals: Vec<(usize, f64)>, out: &mut Vec<Option<u8>>| {
    let mut v = vals;
    let last = |i: usize| mode == Delivery::Weight && !in_view.get(i / cat.n_layers).copied().unwrap_or(true);
    v.sort_by(|a, b| last(a.0).cmp(&last(b.0)).then(b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)));
    let m = v.len().max(2) - 1;
    for (r, (i, _)) in v.into_iter().enumerate() {
      out[i] = Some((255.0 * r as f64 / m as f64).round() as u8);
    }
  };
  match mode {
    Delivery::Share | Delivery::Weight => {
      let vals = open
        .iter()
        .map(|&i| {
          let g = i / cat.n_layers;
          let rows = cat.rows_received(i, got[i]);
          let ow = &cat.object_weight[i];
          let w = ow[((rows / cat.gaussians_per_object.max(1)) as usize).min(ow.len() - 1)];
          (i, if mode == Delivery::Share { q[g] * w / cat.track_weight[i].max(1e-30) } else { w })
        })
        .collect();
      rank_to_prio(vals, &mut out);
    }
    Delivery::Window => {
      let busy = open.iter().filter(|&&i| asked[i]).count();
      let mut cand: Vec<(usize, f64)> =
        open.iter().filter(|&&i| !asked[i]).map(|&i| (i, q[i / cat.n_layers] / size[i] as f64)).collect();
      cand.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
      for &i in open.iter().filter(|&&i| asked[i]) {
        out[i] = Some(128);
      }
      for (i, _) in cand.into_iter().take(window.saturating_sub(busy)) {
        out[i] = Some(128);
      }
    }
    Delivery::Rank | Delivery::Whole => unreachable!("{mode:?} has no per-track delivery priorities"),
  }
  out
}

/// Paper Eq. 1, mapped to a MoQ subscriber priority. c2w is the trace row (NeRF: camera looks along −z).
fn priority(c2w: &[[f32; 4]; 4], centroid: &[f64; 3], w_d: f64, w_a: f64, d_max: f64) -> u8 {
  let pos = [c2w[0][3] as f64, c2w[1][3] as f64, c2w[2][3] as f64];
  let fwd = [-c2w[0][2] as f64, -c2w[1][2] as f64, -c2w[2][2] as f64];
  let v = [centroid[0] - pos[0], centroid[1] - pos[1], centroid[2] - pos[2]];
  let d = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
  let fn_ = (fwd[0] * fwd[0] + fwd[1] * fwd[1] + fwd[2] * fwd[2]).sqrt();
  let cos = if d < 1e-9 { 1.0 } else { (v[0] * fwd[0] + v[1] * fwd[1] + v[2] * fwd[2]) / (d * fn_) };
  let dp = w_d * (1.0 - d.min(d_max) / d_max).max(0.0) + w_a * cos.max(0.0);
  (255.0 * (1.0 - dp / (w_d + w_a))).round().clamp(0.0, 255.0) as u8
}

struct TrackDecoder {
  cat: Arc<Catalog>,
  /// bytes received per track alias
  got: Arc<Mutex<HashMap<u64, u64>>>,
  track_of: Arc<RwLock<HashMap<u64, usize>>>,
}

impl Decoder for TrackDecoder {
  fn batches(&self) -> bool {
    false
  }

  fn decode(&self, obj: &Object) -> Option<Units> {
    let p = obj.payload.as_ref()?;
    *self.got.lock().unwrap().entry(obj.track_alias).or_insert(0) += p.len() as u64;
    let track = self.track_of.read().unwrap().get(&obj.track_alias).copied();
    let rows = track.map_or(0, |i| self.cat.rows_in_object(i, obj.location.object, p.len() as u64));
    Some(Units::Track { track, alias: obj.track_alias, object: obj.location.object, rows, bytes: p.len() as u64 })
  }
}

/// A subscribed track: request id, alias, priority in force, REQUEST_UPDATE sender (a task per subscription owns its
/// request stream).
type Sub = (u64, u64, u8, mpsc::UnboundedSender<RequestUpdate>);
/// SUBSCRIBE_OK replies arrive from per-subscription tasks: under a cap they queue behind data at the relay, so the loop
/// must not wait.
type SubReply = (usize, u64, u8, Result<(u64, ControlStreamHandler)>);

/// Whether two folders (a `--tile-quality-dir` and the folder of `--catalog`) are the same one.
fn same_folder(dir: &str, catalog: &str) -> bool {
  let parent = std::path::Path::new(catalog).parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
  match (std::fs::canonicalize(dir), std::fs::canonicalize(parent)) {
    (Ok(a), Ok(b)) => a == b,
    _ => false,
  }
}

/// The tile quality model scores the same tiles the delivery catalog names: min and max corners equal, tile for tile.
pub fn ensure_same_tile_boxes(delivery: &serde_json::Value, quality: &serde_json::Value) -> Result<()> {
  let corners = |cat: &serde_json::Value, which: &str| -> Result<(serde_json::Value, serde_json::Value)> {
    match (cat.get("tile_min_corners"), cat.get("tile_max_corners")) {
      (Some(a), Some(b)) => Ok((a.clone(), b.clone())),
      _ => anyhow::bail!("{which} catalog: no tile_min_corners / tile_max_corners"),
    }
  };
  anyhow::ensure!(
    corners(delivery, "--catalog")? == corners(quality, "--tile-quality-dir")?,
    "--tile-quality-dir catalog has different tile boxes than --catalog"
  );
  Ok(())
}

/// The tile quality model's spec and catalog files: in `dir`, else the delivery catalog and the spec beside it.
pub fn tile_quality_files(dir: Option<&str>, catalog: &str) -> (String, String) {
  match dir {
    Some(d) => {
      let d = std::path::Path::new(d);
      (d.join("tile_model_online.json").to_string_lossy().into(), d.join("catalog.json").to_string_lossy().into())
    }
    None => (std::path::Path::new(catalog).with_file_name("tile_model_online.json").to_string_lossy().into(), catalog.into()),
  }
}

pub struct ClientRanked {
  cfg: ClientRankedConfig,
  cat: Arc<Catalog>,
  size: Vec<u64>,
  got: Arc<Mutex<HashMap<u64, u64>>>,
  track_of: Arc<RwLock<HashMap<u64, usize>>>,
  tracks_csv: moqtail::log::LogFile,
  q_csv: Option<std::io::BufWriter<moqtail::log::LogFile>>,
  prio_csv: Option<std::io::BufWriter<moqtail::log::LogFile>>,
  loop_csv: Option<std::io::BufWriter<moqtail::log::LogFile>>,
  whole: Option<WholeTile>,
  /// tile quality model of the `--catalog` folder: ranks with `--tile-model online`
  online: Option<Arc<TileModel>>,
  /// tile quality model that scores tiles for `--buffer-policy quality` (`--tile-quality-dir`, else the ranking one)
  quality: Option<Arc<TileModel>>,
  /// ranks with `--tile-model visibility-distance`
  visibility_distance: Option<VisibilityDistance>,
  /// `--delivery weight`: the tile boxes of its in-view test
  view_boxes: Option<(Vec<[f32; 3]>, Vec<[f32; 3]>)>,
  pri: Option<Priorities>,
  subs: Vec<Option<Sub>>,
  /// SUBSCRIBE sent
  asked: Vec<bool>,
  /// layer taken per tile, fixed once subscribed
  chosen: Vec<Option<usize>>,
  reply_tx: mpsc::UnboundedSender<SubReply>,
  reply_rx: mpsc::UnboundedReceiver<SubReply>,
  next_req: Arc<AtomicU64>,
  updates: u64,
}

impl ClientRanked {
  /// `cat_json`: the `--catalog` the core read (`Prepared::catalog`).
  pub fn new(cfg: ClientRankedConfig, cat_json: &serde_json::Value, out_dir: &str) -> Result<Self> {
    let cat: Catalog = serde_json::from_value(cat_json.clone())?;
    let n = cat.track_names.len();
    let size = (0..n).map(|i| cat.track_bytes(i)).collect();
    let whole = if cfg.delivery == Delivery::Whole && !cfg.guard { Some(WholeTile::new(cat_json, (cfg.width, cfg.height))?) } else { None };
    let trace_for = |flag: &str| cfg.trace.as_deref().ok_or_else(|| anyhow::anyhow!("{flag} needs MOQ_TRACE_PATH"));
    let (spec, _) = tile_quality_files(None, &cfg.catalog);
    let online = match cfg.tile_model {
      TileModelSource::Online if !cfg.guard => Some(Arc::new(TileModel::load(&spec, cat_json, trace_for("--tile-model online")?)?)),
      _ => None,
    };
    let quality = match (cfg.buffer_policy, cfg.guard) {
      (p, false) if p.uses_quality() => match cfg.tile_quality_dir.as_deref().filter(|d| !same_folder(d, &cfg.catalog)) {
        Some(d) => {
          let (spec, catalog) = tile_quality_files(Some(d), &cfg.catalog);
          let catalog = crate::client_core::read_json(&catalog)?;
          let model = TileModel::load(&spec, &catalog, trace_for("--buffer-policy quality")?)?;
          anyhow::ensure!(model.n_tiles() == cat.groups.len(), "--tile-quality-dir has {} tiles, --catalog {}", model.n_tiles(), cat.groups.len());
          ensure_same_tile_boxes(cat_json, &catalog)?;
          Some(Arc::new(model))
        }
        None => match &online {
          Some(m) => Some(m.clone()),
          None => Some(Arc::new(TileModel::load(&spec, cat_json, trace_for("--buffer-policy quality")?)?)),
        },
      },
      _ => None,
    };
    let visibility_distance = match cfg.tile_model {
      TileModelSource::VisibilityDistance if !cfg.guard => Some(VisibilityDistance::from_catalog(&cat_json, cfg.width, cfg.height)?),
      _ => None,
    };
    let view_boxes = if cfg.delivery == Delivery::Weight && !cfg.guard {
      anyhow::ensure!(cfg.trace.is_some(), "--delivery weight needs MOQ_TRACE_PATH (out-of-view tiles go last)");
      Some(tile_boxes(cat_json)?)
    } else {
      None
    };
    let ranks_online = matches!(cfg.tile_model, TileModelSource::Online | TileModelSource::VisibilityDistance) && !cfg.guard;
    let pri = if cfg.priorities.is_empty() || cfg.guard || ranks_online {
      None
    } else {
      Some(serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(&cfg.priorities)?))?)
    };
    let mut tracks_csv = moqtail::log::LogFile::create(format!("{out_dir}/tracks.csv"))?;
    writeln!(tracks_csv, "track,name,track_alias,size_bytes")?;
    let q_csv = match ranks_online {
      true => {
        let mut f = std::io::BufWriter::new(moqtail::log::LogFile::create(format!("{out_dir}/q_hat.csv"))?);
        let score = if cfg.tile_model == TileModelSource::VisibilityDistance { "vd_score" } else { "q_hat" };
        writeln!(f, "t_s,frame,tile,{score},prio,dir")?;
        Some(f)
      }
      false => None,
    };
    let prio_csv = if cfg.guard {
      None
    } else {
      let mut f = std::io::BufWriter::new(moqtail::log::LogFile::create(format!("{out_dir}/priorities.csv"))?);
      writeln!(f, "t_s,track,priority")?;
      Some(f)
    };
    let loop_csv = if cfg.guard {
      None
    } else {
      let mut f = std::io::BufWriter::new(moqtail::log::LogFile::create(format!("{out_dir}/loop_ms.csv"))?);
      writeln!(f, "t_s,rank_ms,priority_ms,total_ms")?;
      Some(f)
    };
    let (reply_tx, reply_rx) = mpsc::unbounded_channel();
    let groups = cat.groups.len();
    Ok(Self {
      cfg,
      cat: Arc::new(cat),
      size,
      got: Arc::new(Mutex::new(HashMap::new())),
      track_of: Arc::new(RwLock::new(HashMap::new())),
      tracks_csv,
      q_csv,
      prio_csv,
      loop_csv,
      whole,
      online,
      quality,
      visibility_distance,
      view_boxes,
      pri,
      subs: (0..n).map(|_| None).collect(),
      asked: vec![false; n],
      chosen: vec![None; groups],
      reply_tx,
      reply_rx,
      next_req: Arc::new(AtomicU64::new(1)),
      updates: 0,
    })
  }

  fn json(&self) -> serde_json::Value {
    use clap::ValueEnum;
    serde_json::json!({
      "delivery": self.cfg.delivery.to_possible_value().unwrap().get_name(),
    })
  }
}

impl DeliveryPolicy for ClientRanked {
  fn client_json(&self) -> Option<serde_json::Value> {
    Some(self.json())
  }

  fn link_rate(&self) -> bool {
    self.whole.is_some()
  }

  fn decoder(&self) -> Arc<dyn Decoder> {
    Arc::new(TrackDecoder { cat: self.cat.clone(), got: self.got.clone(), track_of: self.track_of.clone() })
  }

  async fn start(&mut self, ctx: &Ctx) -> Result<()> {
    if ctx.pose_src.predicting() && (self.pri.is_some() || ctx.trace.is_none()) {
      anyhow::bail!("--predict-base-s needs a trace and --tile-model online | visibility-distance or MoQSplat's Eq. 1: a --priorities file ranks at the true pose");
    }
    if ctx.buffer_policy.uses_quality() && ctx.buffer.is_some() && self.quality.is_none() {
      anyhow::bail!("--buffer-policy {:?} needs the tile quality model (tile_model_online.json in --tile-quality-dir or the --catalog folder)", ctx.buffer_policy);
    }
    Ok(())
  }

  fn evictable(&self) -> Vec<bool> {
    self.subs.iter().map(Option::is_some).collect()
  }

  fn tile_quality(&self, poses: &[C2w], score: QualityScore, view_test: bool) -> Option<Vec<f64>> {
    Some(self.quality.as_ref()?.quality(poses, score, view_test))
  }

  /// An evicted track is unsubscribed (its request task resets the stream) and counts as never requested, so its
  /// direction is picked again.
  fn evicted(&mut self, tracks: &[usize]) {
    for &i in tracks {
      self.subs[i] = None;
      self.asked[i] = false;
      self.chosen[i / self.cat.n_layers] = None;
      if let Some(w) = &mut self.whole {
        w.evicted(i);
      }
    }
  }

  async fn tick(&mut self, ctx: &mut Ctx) -> Result<Flow> {
    let started = std::time::Instant::now();
    let cfg = &self.cfg;
    let cat = self.cat.clone();
    let n = cat.track_names.len();
    let (t_tick, frame, ticks) = (ctx.t_tick, ctx.frame, ctx.ticks);
    let t0 = ctx.t0;
    let mut got_now = self.got.lock().unwrap().clone();
    if let Some(b) = &ctx.buffer {
      // a track's received count = bytes held now
      let b = b.lock().unwrap();
      for (i, s) in self.subs.iter().enumerate() {
        if let Some(s) = s {
          got_now.insert(s.1, b.bytes_held(i));
        }
      }
    }
    let pose_now = match &ctx.trace {
      Some(t) => Some(ctx.pose_src.at(&t.frames, ctx.fps, frame, ctx.conn.rtt().as_secs_f64())?),
      None => None,
    };
    let plan: Option<Plan> = match (&self.pri, &self.visibility_distance, &self.online) {
      (Some(p), _, _) => {
        let f = frame.min(p.prio.len() - 1);
        Some(Plan { q: p.q.get(f.min(p.q.len().saturating_sub(1))).cloned().unwrap_or_default(), prio: p.prio[f].clone(), dir: p.dir[f.min(p.dir.len() - 1)].clone() })
      }
      (None, vd, online) if vd.is_some() || online.is_some() => {
        // the models read the trace pose as f64
        let (Some(pose), Some(trace)) = (pose_now, &ctx.trace) else {
          anyhow::bail!("--tile-model {} needs MOQ_TRACE_PATH", if vd.is_some() { "visibility-distance" } else { "online" });
        };
        let pose = pose.map(|r| r.map(|v| v as f64));
        let pl = match (vd, online) {
          (Some(v), _) => v.plan_at(&pose, trace.camera_angle_x as f64),
          (None, Some(m)) if ctx.pose_src.predicting() => m.plan_at(&pose),
          (None, Some(m)) => m.plan(frame),
          (None, None) => unreachable!(),
        };
        if let Some(w) = &mut self.q_csv {
          let t = t0.elapsed().as_secs_f64();
          for g in 0..pl.q.len() {
            writeln!(w, "{:.6},{},{},{:e},{},{}", t, frame, g, pl.q[g], pl.prio[g], pl.dir[g])?;
          }
        }
        Some(pl)
      }
      _ => None,
    };
    let rank_ms = started.elapsed().as_secs_f64() * 1e3;
    let dprio: Option<Vec<Option<u8>>> = match &plan {
      Some(p) if cfg.delivery != Delivery::Rank => {
        let track: Vec<usize> = (0..cat.groups.len()).map(|g| g * cat.n_layers + self.chosen[g].unwrap_or(p.dir[g])).collect();
        let got_i: Vec<u64> = (0..n).map(|i| self.subs[i].as_ref().and_then(|s| got_now.get(&s.1).copied()).unwrap_or(0)).collect();
        Some(match (&mut self.whole, &ctx.trace) {
          (Some(w), Some(t)) => {
            let rate = Some(ctx.link_rate.bytes_per_s()).filter(|&r| r > 0.0).unwrap_or_else(initial_rate);
            w.plan(&t.frames[frame].transform_matrix, t.camera_angle_x as f64, &p.prio, &self.size, &got_i, ctx.loop_ms as f64 / 1e3, ctx.conn.rtt().as_secs_f64(), rate)
          }
          _ => {
            let in_view = match (&self.view_boxes, pose_now) {
              (Some((mn, mx)), Some(pose)) => {
                let fov = ctx.trace.as_ref().map_or(0.0, |t| t.camera_angle_x as f64);
                tiles_in_view(mn, mx, &pose.map(|r| r.map(|v| v as f64)), fov, cfg.width, cfg.height)
              }
              _ => vec![],
            };
            delivery_priorities(cfg.delivery, cfg.window, &p.q, &cat, &self.size, &track, &got_i, &self.asked, &in_view)
          }
        })
      }
      _ => None,
    };
    let priority_ms = started.elapsed().as_secs_f64() * 1e3 - rank_ms;
    while let Ok((i, req, prio, reply)) = self.reply_rx.try_recv() {
      let (alias, mut rs) = reply?;
      writeln!(self.tracks_csv, "{},{},{},{}", i, cat.track_names[i], alias, self.size[i])?;
      let (utx, mut urx) = mpsc::unbounded_channel::<RequestUpdate>();
      tokio::spawn(async move {
        // only the newest priority matters, and the next update does not wait for the relay's REQUEST_OK (unread replies
        // cost a few bytes of stream credit each)
        while let Some(mut up) = urx.recv().await {
          while let Ok(newer) = urx.try_recv() {
            up = newer;
          }
          if rs.send(&ControlMessage::RequestUpdate(Box::new(up))).await.is_err() {
            break;
          }
        }
        rs.reset_and_stop(StreamResetCode::Cancelled.to_u64()); // sender dropped (evicted, or the run ended): UNSUBSCRIBE
      });
      self.subs[i] = Some((req, alias, prio, utx)); // a priority changed since SUBSCRIBE goes out as REQUEST_UPDATE below
    }
    // limit on tracks subscribed and not complete: --max-subscribed, ramped up from --ramp-start by --ramp-step per tick
    let mut cap = if cfg.max_subscribed == 0 { n } else { cfg.max_subscribed };
    if cfg.ramp_step > 0 {
      cap = cap.min(cfg.ramp_start.saturating_add(cfg.ramp_step.saturating_mul(ticks - 1)));
    }
    let mut slots = if cap >= n {
      usize::MAX
    } else {
      let open = (0..n)
        .filter(|&i| self.asked[i] && !self.subs[i].as_ref().is_some_and(|s| got_now.get(&s.1).copied().unwrap_or(0) >= self.size[i]))
        .count();
      cap.saturating_sub(open)
    };
    let evictable = if ctx.buffer.is_some() { self.evictable() } else { vec![] };
    let mut order: Vec<usize> = (0..n).collect();
    if let Some(p) = &plan {
      order.sort_by_key(|&i| p.prio[i / cat.n_layers]); // most urgent SUBSCRIBE first
    }
    for i in order {
      let (g, l) = (i / cat.n_layers, i % cat.n_layers);
      if let Some(p) = &plan {
        if *self.chosen[g].get_or_insert(p.dir[g]) != l {
          continue;
        }
      }
      let prio = match (&plan, &ctx.trace) {
        (Some(_), _) if dprio.is_some() => match dprio.as_ref().unwrap()[i] {
          Some(p) => p,
          None if self.subs[i].is_none() && !self.asked[i] => {
            self.chosen[g] = None; // not requested yet: the direction is picked when it is
            continue;
          }
          None => 255, // complete
        },
        (Some(p), _) => p.prio[g],
        (None, Some(_)) => priority(pose_now.as_ref().unwrap(), &cat.groups[g].centroid, cfg.w_d, cfg.w_a, cfg.d_max),
        (None, None) => 128,
      };
      match &mut self.subs[i] {
        None if self.asked[i] => {} // waiting for SUBSCRIBE_OK
        None if slots == 0 => {
          self.chosen[g] = None; // over the limit: the direction is picked when it goes out
        }
        None if ctx.buffer.as_ref().is_some_and(|b| !b.lock().unwrap().admit(i, &evictable)) => {
          self.chosen[g] = None; // buffer full and this track would be the next victim
        }
        None => {
          if let Some(b) = &ctx.buffer {
            b.lock().unwrap().on_subscribe(i);
          }
          if slots != usize::MAX {
            slots -= 1; // slots > 0 here
          }
          self.asked[i] = true;
          if let Some(w) = &mut self.prio_csv {
            writeln!(w, "{:.6},{},{}", t_tick, cat.track_names[i], prio)?;
          }
          // from the first object: the relay serves a late joiner the cached track
          let mut sub = Subscribe::new_absolute_start(
            0, // set per attempt below
            Tuple::from_utf8_path(&cfg.namespace),
            TupleField::from_utf8(&cat.track_names[i]),
            Location::new(0, 0),
            vec![
              MessageParameter::new_subscriber_priority(prio),
              MessageParameter::new_group_order(GroupOrder::Ascending),
              MessageParameter::new_forward(true),
            ],
          );
          // the guard can start before the publisher announced its namespace: retry for up to 60 s
          let (conn, stx, name, guard, next_req) =
            (ctx.conn.clone(), self.reply_tx.clone(), cat.track_names[i].clone(), cfg.guard, self.next_req.clone());
          let name_log = name.clone();
          let (track_of, subs_csv) = (self.track_of.clone(), ctx.subscribes.clone());
          tokio::spawn(async move {
            let t_sub = t0.elapsed().as_secs_f64();
            let mut req = 0;
            let reply: Result<(u64, ControlStreamHandler)> = async {
              let mut tries = 0;
              loop {
                // every attempt is a new request (MoQT: request ids are unique in a session): the relay keeps
                // per-request state by id, so a reused id lets its cleanup of the earlier attempt remove the new one's
                req = next_req.fetch_add(1, Ordering::Relaxed);
                sub.request_id = req;
                match ControlStreamHandler::subscribe(&conn, sub.clone()).await {
                  Ok((rs, ok)) => return Ok((ok.track_alias, rs)),
                  Err(SubscribeError::Refused(ControlMessage::RequestError(_))) if guard && tries < 60 => {
                    tries += 1;
                    tokio::time::sleep(Duration::from_secs(1)).await;
                  }
                  Err(e) => anyhow::bail!("SUBSCRIBE {}: {}", name, e),
                }
              }
            }
            .await;
            if let Ok((alias, _)) = &reply {
              track_of.write().unwrap().insert(*alias, i); // before any data of this track is logged
              subs_csv.record(t_sub, req, *alias, &name_log);
            }
            let _ = stx.send((i, req, prio, reply));
          });
        }
        Some((req, alias, old, utx)) => {
          // changed priority on a track still downloading: REQUEST_UPDATE
          if got_now.get(&*alias).copied().unwrap_or(0) < self.size[i] {
            if prio != *old {
              let up = RequestUpdate::new(self.next_req.fetch_add(1, Ordering::Relaxed), *req, vec![MessageParameter::new_subscriber_priority(prio)]);
              let _ = utx.send(up);
              *old = prio;
              self.updates += 1;
            }
            if let Some(w) = &mut self.prio_csv {
              writeln!(w, "{:.6},{},{}", t_tick, cat.track_names[i], *old)?;
            }
          }
        }
      }
    }
    self.tracks_csv.flush()?;
    if let Some(w) = &mut self.loop_csv {
      writeln!(w, "{:.6},{:.4},{:.4},{:.4}", t_tick, rank_ms, priority_ms, started.elapsed().as_secs_f64() * 1e3)?;
    }
    if cfg.guard {
      let all = (0..n).all(|i| self.subs[i].as_ref().is_some_and(|s| got_now.get(&s.1).copied().unwrap_or(0) >= self.size[i]));
      if all {
        std::fs::write(format!("{}/READY", ctx.out_dir), b"")?;
      }
    } else if ctx.trace.is_some() && t0.elapsed().as_secs_f64() * ctx.fps as f64 >= ctx.n_frames() as f64 {
      return Ok(Flow::Done);
    }
    Ok(Flow::Continue)
  }

  fn finish(&mut self) -> Result<()> {
    for w in [&mut self.q_csv, &mut self.prio_csv, &mut self.loop_csv].into_iter().flatten() {
      w.flush()?;
    }
    info!("[client-ranked] {} priority updates", self.updates);
    self.subs.clear(); // the request tasks reset their streams: UNSUBSCRIBE
    Ok(())
  }
}

#[cfg(test)]
mod tests {
  use super::{delivery_priorities, ensure_same_tile_boxes, priority, same_folder, Catalog};
  use crate::cli::Delivery;

  #[test]
  fn tile_boxes_compared_exactly() {
    let cat = |max: f64| -> serde_json::Value {
      serde_json::from_str(&format!(r#"{{"tile_min_corners":[[0,0,0]],"tile_max_corners":[[1,1,{max}]]}}"#)).unwrap()
    };
    assert!(ensure_same_tile_boxes(&cat(1.0), &cat(1.0)).is_ok());
    assert!(ensure_same_tile_boxes(&cat(1.0), &cat(1.0000001)).is_err());
    let d = std::env::temp_dir();
    assert!(same_folder(d.to_str().unwrap(), d.join("a.json").to_str().unwrap()));
  }

  /// Tile 0 weighs 1.0 and is out of view, tile 1 weighs 0.1 and is in view: `--delivery weight` asks for tile 1 first
  /// (without the view gate tile 0 goes first); `--delivery share` does not look at the view.
  #[test]
  fn weight_delivery_puts_tiles_out_of_view_last() {
    let cat: Catalog = serde_json::from_str(
      r#"{"track_names":["a","b"],"groups":[],"n_layers":1,"row_bytes":236,"header_bytes":[0,0],"index_offsets":[0,10,20],
          "gaussians_per_object":10,"object_weight":[[1.0],[0.1]],"track_weight":[1.0,0.1]}"#,
    )
    .unwrap();
    let prio = |mode, in_view: &[bool]| delivery_priorities(mode, 0, &[1.0, 1.0], &cat, &[100, 100], &[0, 1], &[0, 0], &[false; 2], in_view);
    assert_eq!(prio(Delivery::Weight, &[false, true]), vec![Some(255), Some(0)]);
    assert_eq!(prio(Delivery::Weight, &[true, true]), vec![Some(0), Some(255)]);
    assert_eq!(prio(Delivery::Share, &[false, true]), vec![Some(0), Some(255)]);
  }

  #[test]
  fn coded_track_progress_counts_whole_objects() {
    let cat: Catalog = serde_json::from_str(
      r#"{"track_names":["t"],"groups":[],"n_layers":1,"row_bytes":236,"header_bytes":[100],"index_offsets":[0,2500],
          "gaussians_per_object":1024,"coded_bytes":[70],"object_end_bytes":[[30,60,70]]}"#,
    )
    .unwrap();
    assert_eq!(cat.track_bytes(0), 70);
    assert_eq!(cat.rows_received(0, 29), 0);
    assert_eq!(cat.rows_received(0, 30), 1024);
    assert_eq!(cat.rows_received(0, 69), 2048);
    assert_eq!(cat.rows_received(0, 70), 2500); // all three objects, the last one short
  }

  #[test]
  fn raw_track_progress_is_rows() {
    let cat: Catalog = serde_json::from_str(
      r#"{"track_names":["t"],"groups":[],"n_layers":1,"row_bytes":236,"header_bytes":[100],"index_offsets":[0,10]}"#,
    )
    .unwrap();
    assert_eq!(cat.track_bytes(0), 100 + 10 * 236);
    assert_eq!(cat.rows_received(0, 100 + 3 * 236 + 5), 3);
  }

  #[test]
  fn rows_logged_per_object() {
    let raw: Catalog = serde_json::from_str(
      r#"{"track_names":["t"],"groups":[],"n_layers":1,"row_bytes":236,"header_bytes":[100],"index_offsets":[0,10]}"#,
    )
    .unwrap();
    assert_eq!(raw.rows_in_object(0, 0, 100 + 4 * 236), 4); // first object carries the PLY header
    assert_eq!(raw.rows_in_object(0, 1, 6 * 236), 6);
    let coded: Catalog = serde_json::from_str(
      r#"{"track_names":["t"],"groups":[],"n_layers":1,"row_bytes":236,"header_bytes":[100],"index_offsets":[0,2500],
          "gaussians_per_object":1024,"coded_bytes":[70],"object_end_bytes":[[30,60,70]]}"#,
    )
    .unwrap();
    assert_eq!(coded.rows_in_object(0, 0, 30), 1024);
    assert_eq!(coded.rows_in_object(0, 2, 10), 2500 - 2048); // last object holds the remainder
  }

  // camera at origin looking along −z (identity c2w)
  const EYE: [[f32; 4]; 4] = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]];

  #[test]
  fn eq1_extremes() {
    assert_eq!(priority(&EYE, &[0.0, 0.0, -1e-6], 0.5, 0.5, 50.0), 0); // on top of it, dead ahead
    assert_eq!(priority(&EYE, &[0.0, 0.0, 100.0], 0.5, 0.5, 50.0), 255); // far and behind
    assert_eq!(priority(&EYE, &[0.0, 0.0, -50.0], 0.5, 0.5, 50.0), 128); // at D_max ahead: ΔP = 0.5
    assert_eq!(priority(&EYE, &[25.0, 0.0, 0.0], 0.5, 0.5, 50.0), 191); // half D_max, 90° off: ΔP = 0.25
  }
}

/// QUIC's initial rate (BBR's initial window over the initial RTT), bytes/s: the whole-tile budget until the relay's
/// first rate sample arrives.
fn initial_rate() -> f64 {
  predictors::link_rate::initial_bytes_per_s(moqtail::transport::connection::bbr_initial_window())
}
