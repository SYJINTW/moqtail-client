//! Client-ranked delivery (`-c client-ranked`: MoQSplat, single-order, VCUTS (Client), tile-based, LTS-like): the client
//! ranks tiles and asks the server for tracks. The group priority loop. No rendering; quality is rendered offline.
//!
//! - catalog (`--catalog`): one track `tile_g_0_0_L` per (group g, layer L)
//! - every `--loop-ms`, per group, at the current pose (MoQSplat Eq. 1):
//!   ΔP = W_d · max(0, 1 − min(D, D_max) / D_max) + W_a · max(0, cos θ)
//!   D = distance camera → group centroid, θ = angle between view direction and the direction to the centroid.
//!   Subscriber priority = round(255 · (1 − ΔP / (W_d + W_a))) (0 = most urgent).
//! - missing track: Standalone FETCH of its one group, from the first object the client does not hold (draft-18 §10.12.1: a
//!   SUBSCRIBE delivers only what is published after it); downloading: REQUEST_UPDATE on the FETCH's request stream when the
//!   priority changed; complete: nothing. A track's alias in the logs is its index in the catalog (a FETCH has none).
//! - tells the core each answered FETCH for `subscribes.csv`; writes `tracks.csv`, `priorities.csv` (priority in force per downloading track per tick), `loop_ms.csv` (compute time of each tick: ranking, priorities, whole tick), `q_hat.csv`
//!   to `--save-frame-dir`, and its `client.json` keys (delivery mode, known rate; the core writes the file)
//! - an evicted track's FETCH is cancelled and the track may be requested again; `--delivery whole`: LTS-like whole tiles (whole_tile.rs)

use crate::arrivals::Units;
use crate::cli::TileModelSource;
use crate::client_core::{Ctx, Decoder, DeliveryPolicy, Flow};
use crate::buffer::QualityScore;
use crate::tile_model::{Plan, TileModel, VisBox, VisibilityDistance, tiles_in_view, view_boxes};
use gsmoq_rank::delivery::{Catalog, Delivery, delivery_priorities, priority};
use gsmoq_rank::requests::{Action, Ranking, Requests};
use crate::whole_tile::WholeTile;
use anyhow::Result;
use moqtail::model::common::location::Location;
use moqtail::model::common::tuple::{Tuple, TupleField};
use moqtail::model::control::control_message::ControlMessage;
use moqtail::model::control::request_update::RequestUpdate;
use moqtail::model::control::fetch::{Fetch, StandaloneFetchProps};
use moqtail::model::data::object::Object;
use moqtail::model::error::StreamResetCode;
use moqtail::model::parameter::message_parameter::MessageParameter;
use moqtail::transport::control_stream_handler::ControlStreamHandler;
use moqtail::transport::data_stream_handler::FetchRequest;
use predictors::viewport::C2w;
use serde::Deserialize;
use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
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
  pub visibility_box: VisBox,
  pub tile_model_variant: Option<String>,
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

/// Bytes received per track. Without a buffer: what arrived of it, 0 for a track not requested. With one (`buffer`: per
/// track the bytes held, and the bytes a request of it skips): a requested track's bytes held (the count of arrivals would
/// include what was evicted or dropped, and an earlier request of the track); of a track not requested the bytes skipped.
fn received(subs: &[Option<Sub>], got_now: &HashMap<u64, u64>, buffer: Option<&(Vec<u64>, Vec<u64>)>) -> Vec<u64> {
  let got = |(i, s): (usize, &Option<Sub>)| match (s, buffer) {
    (Some(_), Some((held, _))) => held[i],
    (None, Some((_, skipped))) => skipped[i],
    (Some(_), None) => got_now.get(&(i as u64)).copied().unwrap_or(0),
    (None, None) => 0,
  };
  subs.iter().enumerate().map(got).collect()
}

struct TrackDecoder {
  cat: Arc<Catalog>,
  /// bytes received per track alias (the track's index in the catalog: `Ctx::fetches`)
  got: Arc<Mutex<HashMap<u64, u64>>>,
}

impl Decoder for TrackDecoder {
  fn batches(&self) -> bool {
    false
  }

  fn decode(&self, obj: &Object) -> Option<Units> {
    let p = obj.payload.as_ref()?;
    *self.got.lock().unwrap().entry(obj.track_alias).or_insert(0) += p.len() as u64;
    let track = Some(obj.track_alias as usize).filter(|&i| i < self.cat.track_names.len());
    let rows = track.map_or(0, |i| self.cat.rows_in_object(i, obj.location.object, p.len() as u64));
    Some(Units::Track { track, alias: obj.track_alias, object: obj.location.object, rows, bytes: p.len() as u64 })
  }
}

/// A requested track: its FETCH's request id and REQUEST_UPDATE sender (a task per FETCH owns its request stream; the
/// priority in force is `Requests`').
type Sub = (u64, mpsc::UnboundedSender<RequestUpdate>);
/// FETCH_OK replies arrive from per-FETCH tasks: under a cap they queue behind data at the relay, so the loop must not wait.
type SubReply = (usize, u64, u8, Result<ControlStreamHandler>);

/// Whether two folders (a `--tile-quality-dir` and the folder of `--catalog`) are the same one.
fn same_folder(dir: &str, catalog: &str) -> bool {
  let parent = std::path::Path::new(catalog).parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
  match (std::fs::canonicalize(dir), std::fs::canonicalize(parent)) {
    (Ok(a), Ok(b)) => a == b,
    _ => false,
  }
}

/// The tile quality model scores the same tiles the delivery catalog names: min and max corners equal, tile for tile,
/// and so are the in-view boxes of `vb` (the model's in-view test and the buffer's must agree).
pub fn ensure_same_tile_boxes(delivery: &serde_json::Value, quality: &serde_json::Value, vb: VisBox) -> Result<()> {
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
  anyhow::ensure!(
    view_boxes(delivery, vb)? == view_boxes(quality, vb)?,
    "--tile-quality-dir catalog has different in-view boxes ({vb:?}) than --catalog"
  );
  Ok(())
}

/// The tile quality model's spec and catalog files: in `dir`, else the delivery catalog and the spec beside it.
/// With `--visibility-box extent` the spec of the model trained on the extent boxes (`tile_model_online_extent.json`, GS-MOQT
/// data/export_tile_model.py --visibility-box extent): its v_k input was computed on those boxes. `variant`: the spec of a
/// candidate model exported under that name (`--tile-model-variant`), none = the scene's own.
pub fn tile_quality_files(dir: Option<&str>, catalog: &str, vb: VisBox, variant: Option<&str>) -> (String, String) {
  let spec = &format!("tile_model_online{}{}.json", if vb == VisBox::Extent { "_extent" } else { "" }, variant.map(|v| format!("_{v}")).unwrap_or_default());
  match dir {
    Some(d) => {
      let d = std::path::Path::new(d);
      (d.join(spec).to_string_lossy().into(), d.join("catalog.json").to_string_lossy().into())
    }
    None => (std::path::Path::new(catalog).with_file_name(spec).to_string_lossy().into(), catalog.into()),
  }
}

pub struct ClientRanked {
  cfg: ClientRankedConfig,
  cat: Arc<Catalog>,
  size: Vec<u64>,
  got: Arc<Mutex<HashMap<u64, u64>>>,
  tracks_csv: moqtail::log::LogFile,
  q_csv: Option<std::io::BufWriter<moqtail::log::LogFile>>,
  prio_csv: std::io::BufWriter<moqtail::log::LogFile>,
  loop_csv: std::io::BufWriter<moqtail::log::LogFile>,
  whole: Option<WholeTile>,
  /// tile quality model of the `--catalog` folder: ranks with `--tile-model online`
  online: Option<Arc<TileModel>>,
  /// tile quality model that scores tiles for `--buffer-policy quality` (`--tile-quality-dir`, else the ranking one)
  quality: Option<Arc<TileModel>>,
  /// ranks with `--tile-model visibility-distance`
  visibility_distance: Option<VisibilityDistance>,
  /// `--delivery weight`: the tile boxes of its in-view test
  weight_gate_boxes: Option<(Vec<[f32; 3]>, Vec<[f32; 3]>)>,
  pri: Option<Priorities>,
  subs: Vec<Option<Sub>>,
  /// which tracks to SUBSCRIBE and REQUEST_UPDATE each tick (`libs/gsmoq-rank`)
  requests: Requests,
  /// per track: bytes of its first objects that its latest SUBSCRIBE skipped (the buffer held them)
  skipped: Vec<u64>,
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
    let size = cat.sizes();
    let whole = if cfg.delivery == Delivery::Whole { Some(WholeTile::new(cat_json, (cfg.width, cfg.height), cfg.visibility_box)?) } else { None };
    let trace_for = |flag: &str| cfg.trace.as_deref().ok_or_else(|| anyhow::anyhow!("{flag} needs MOQ_TRACE_PATH"));
    let (spec, _) = tile_quality_files(None, &cfg.catalog, cfg.visibility_box, cfg.tile_model_variant.as_deref());
    let online = match cfg.tile_model {
      TileModelSource::Online => Some(Arc::new(TileModel::load(&spec, cat_json, trace_for("--tile-model online")?, cfg.visibility_box)?)),
      _ => None,
    };
    let quality = match cfg.buffer_policy {
      p if p.uses_quality() => match cfg.tile_quality_dir.as_deref().filter(|d| !same_folder(d, &cfg.catalog)) {
        Some(d) => {
          let (spec, catalog) = tile_quality_files(Some(d), &cfg.catalog, cfg.visibility_box, cfg.tile_model_variant.as_deref());
          let catalog = crate::client_core::read_json(&catalog)?;
          let model = TileModel::load(&spec, &catalog, trace_for("--buffer-policy quality")?, cfg.visibility_box)?;
          anyhow::ensure!(model.n_tiles() == cat.groups.len(), "--tile-quality-dir has {} tiles, --catalog {}", model.n_tiles(), cat.groups.len());
          ensure_same_tile_boxes(cat_json, &catalog, cfg.visibility_box)?;
          Some(Arc::new(model))
        }
        None => match &online {
          Some(m) => Some(m.clone()),
          None => Some(Arc::new(TileModel::load(&spec, cat_json, trace_for("--buffer-policy quality")?, cfg.visibility_box)?)),
        },
      },
      _ => None,
    };
    let visibility_distance = match cfg.tile_model {
      TileModelSource::VisibilityDistance => Some(VisibilityDistance::from_catalog(&cat_json, cfg.width, cfg.height, cfg.visibility_box)?),
      _ => None,
    };
    let weight_gate_boxes = if cfg.delivery == Delivery::Weight {
      anyhow::ensure!(cfg.trace.is_some(), "--delivery weight needs MOQ_TRACE_PATH (out-of-view tiles go last)");
      Some(view_boxes(cat_json, cfg.visibility_box)?)
    } else {
      None
    };
    let ranks_online = matches!(cfg.tile_model, TileModelSource::Online | TileModelSource::VisibilityDistance);
    let pri = if cfg.priorities.is_empty() || ranks_online {
      None
    } else {
      Some(serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(&cfg.priorities)?))?)
    };
    let mut tracks_csv = moqtail::log::LogFile::create(format!("{out_dir}/tracks.csv"))?;
    writeln!(tracks_csv, "{}", gsmoq_rank::logs::TRACKS)?;
    let q_csv = match ranks_online {
      true => {
        let mut f = std::io::BufWriter::new(moqtail::log::LogFile::create(format!("{out_dir}/q_hat.csv"))?);
        let score = if cfg.tile_model == TileModelSource::VisibilityDistance { "vd_score" } else { "q_hat" };
        writeln!(f, "t_s,frame,tile,{score},prio,dir")?;
        Some(f)
      }
      false => None,
    };
    let mut prio_csv = std::io::BufWriter::new(moqtail::log::LogFile::create(format!("{out_dir}/priorities.csv"))?);
    writeln!(prio_csv, "{}", gsmoq_rank::logs::PRIORITIES)?;
    let mut loop_csv = std::io::BufWriter::new(moqtail::log::LogFile::create(format!("{out_dir}/loop_ms.csv"))?);
    writeln!(loop_csv, "t_s,rank_ms,priority_ms,total_ms")?;
    let (reply_tx, reply_rx) = mpsc::unbounded_channel();
    let requests = Requests::new(cat.groups.len(), n, cat.n_layers);
    Ok(Self {
      cfg,
      cat: Arc::new(cat),
      size,
      got: Arc::new(Mutex::new(HashMap::new())),
      tracks_csv,
      q_csv,
      prio_csv,
      loop_csv,
      whole,
      skipped: vec![0; n],
      online,
      quality,
      visibility_distance,
      weight_gate_boxes,
      pri,
      subs: (0..n).map(|_| None).collect(),
      requests,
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
    Arc::new(TrackDecoder { cat: self.cat.clone(), got: self.got.clone() })
  }

  async fn start(&mut self, ctx: &Ctx) -> Result<()> {
    if ctx.pose_src.predicting() && (self.pri.is_some() || ctx.trace.is_none()) {
      anyhow::bail!("--predict-base-s needs a trace and --tile-model online | visibility-distance or MoQSplat's Eq. 1: a --priorities file ranks at the true pose");
    }
    if ctx.buffer_policy.uses_quality() && ctx.buffer.is_some() && self.quality.is_none() {
      anyhow::bail!("--buffer-policy {:?} needs the tile quality model (its exported tile_model_online*.json in --tile-quality-dir or the --catalog folder)", ctx.buffer_policy);
    }
    Ok(())
  }

  /// Not while its FETCH waits for the answer: there is nothing to cancel yet. A track not requested now can still
  /// hold its first objects (`--buffer-unit object`), and those can go.
  fn evictable(&self) -> Vec<bool> {
    self.subs.iter().zip(self.requests.asked()).map(|(s, &asked)| s.is_some() || !asked).collect()
  }

  fn tile_quality(&self, poses: &[C2w], score: QualityScore, view_test: bool) -> Option<Vec<f64>> {
    Some(self.quality.as_ref()?.quality(poses, score, view_test))
  }

  /// An evicted track's FETCH is cancelled (its request task resets the stream) and it counts as never requested, so its
  /// direction is picked again.
  fn evicted(&mut self, tracks: &[usize]) {
    for &i in tracks {
      self.subs[i] = None;
      self.requests.evicted(i);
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
    let got_now = self.got.lock().unwrap().clone();
    // per track the bytes held now, and the bytes of its first objects that its FETCH skips: the one waiting for its
    // answer (`skipped`), else the next one (not 0 only when the buffer kept the track's first objects, `--buffer-unit object`)
    let held = ctx.buffer.as_ref().map(|b| {
      let (b, asked) = (b.lock().unwrap(), self.requests.asked());
      ((0..n).map(|i| b.bytes_held(i)).collect::<Vec<_>>(), (0..n).map(|i| if asked[i] { self.skipped[i] } else { b.prefix_bytes(i) }).collect::<Vec<_>>())
    });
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
        let track = self.requests.tracks(&p.dir);
        // priorities rank with what was known before this tick's FETCH_OKs
        let got_before_ok = received(&self.subs, &got_now, held.as_ref());
        Some(match (&mut self.whole, &ctx.trace) {
          (Some(w), Some(t)) => {
            let rate = Some(ctx.link_rate.bytes_per_s()).filter(|&r| r > 0.0).unwrap_or_else(initial_rate);
            w.plan(&t.frames[frame].transform_matrix, t.camera_angle_x as f64, &p.prio, &self.size, &got_before_ok, ctx.loop_ms as f64 / 1e3, ctx.conn.rtt().as_secs_f64(), rate)
          }
          _ => {
            let in_view = match (&self.weight_gate_boxes, pose_now) {
              (Some((mn, mx)), Some(pose)) => {
                let fov = ctx.trace.as_ref().map_or(0.0, |t| t.camera_angle_x as f64);
                tiles_in_view(mn, mx, &pose.map(|r| r.map(|v| v as f64)), fov, cfg.width, cfg.height)
              }
              _ => vec![],
            };
            delivery_priorities(cfg.delivery, cfg.window, &p.q, &cat, &self.size, &track, &got_before_ok, self.requests.asked(), &in_view)
          }
        })
      }
      _ => None,
    };
    let priority_ms = started.elapsed().as_secs_f64() * 1e3 - rank_ms;
    while let Ok((i, req, prio, reply)) = self.reply_rx.try_recv() {
      let mut rs = reply?;
      writeln!(self.tracks_csv, "{}", gsmoq_rank::logs::track_row(i, &cat.track_names[i], self.size[i]))?;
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
        // sender dropped (evicted, or the run ended): the FETCH is cancelled (draft-18 §10.12), the relay resets its data stream
        rs.reset_and_stop(StreamResetCode::Cancelled.to_u64());
      });
      self.subs[i] = Some((req, utx));
      self.requests.subscribed(i, prio); // a priority changed since the FETCH goes out as REQUEST_UPDATE below
    }
    // limit on tracks subscribed and not complete: --max-subscribed, ramped up from --ramp-start by --ramp-step per tick
    let mut cap = if cfg.max_subscribed == 0 { n } else { cfg.max_subscribed };
    if cfg.ramp_step > 0 {
      cap = cap.min(cfg.ramp_start.saturating_add(cfg.ramp_step.saturating_mul(ticks - 1)));
    }
    let evictable = if ctx.buffer.is_some() { self.evictable() } else { vec![] };
    let ranking = plan.as_ref().map(|p| Ranking { prio: &p.prio, dir: &p.dir, delivery: dprio.as_deref() });
    // MoQSplat Eq. 1 (no tile ranking): needs the trace pose
    let eq1 = |g: usize| match pose_now {
      Some(pose) => priority(&pose, &cat.groups[g].centroid, cfg.w_d, cfg.w_a, cfg.d_max),
      None => 128,
    };
    let buffer = ctx.buffer.as_ref();
    // the request decisions see the tracks this tick's FETCH_OKs answered
    let got = received(&self.subs, &got_now, held.as_ref());
    // the buffer books a track it admits before the next one is looked at
    let admit = |i: usize| match buffer {
      Some(b) => {
        let mut b = b.lock().unwrap();
        b.admit(i, &evictable) && {
          b.on_subscribe(i);
          true
        }
      }
      None => true,
    };
    for action in self.requests.tick(ranking.as_ref(), eq1, &self.size, &got, cap, admit) {
      match action {
        Action::Subscribe { track: i, prio } => {
          writeln!(self.prio_csv, "{}", gsmoq_rank::logs::priority_row(t_tick, &cat.track_names[i], prio))?;
          // from the first object the client does not hold (object 0, unless the buffer kept the track's first objects) to the
          // end of the track's one group (End object 0: the whole group, draft-18 §10.12.2)
          let skip = buffer.map_or((0, 0), |b| {
            let b = b.lock().unwrap();
            (b.next_object(i), b.prefix_bytes(i))
          });
          self.skipped[i] = skip.1;
          let range = StandaloneFetchProps {
            track_namespace: Tuple::from_utf8_path(&cfg.namespace),
            track_name: TupleField::from_utf8(&cat.track_names[i]),
            start_location: Location::new(0, skip.0),
            end_location: Location::new(0, 0),
          };
          let (conn, stx, name, next_req) = (ctx.conn.clone(), self.reply_tx.clone(), cat.track_names[i].clone(), self.next_req.clone());
          let (fetches, subs_csv) = (ctx.fetches.clone(), ctx.subscribes.clone());
          tokio::spawn(async move {
            let t_sub = t0.elapsed().as_secs_f64();
            // a new request each time a track is asked for (MoQT: request ids are unique in a session): the relay keeps
            // per-request state by id, so a reused id lets its cleanup of the earlier request remove the new one's
            let req = next_req.fetch_add(1, Ordering::Relaxed);
            let fetch = Fetch::new_standalone(req, range, vec![MessageParameter::new_subscriber_priority(prio)]);
            // before the FETCH leaves: its data stream can arrive before its FETCH_OK is read here
            fetches.write().await.insert(req, FetchRequest::new(req, 0, fetch.clone(), i as u64));
            let reply = match ControlStreamHandler::fetch(&conn, fetch).await {
              Ok((rs, _)) => {
                subs_csv.record(t_sub, req, i as u64, &name, skip);
                Ok(rs)
              }
              Err(e) => Err(anyhow::anyhow!("FETCH {}: {}", name, e)),
            };
            let _ = stx.send((i, req, prio, reply));
          });
        }
        Action::Update { track: i, prio } => {
          let (req, utx) = self.subs[i].as_ref().expect("an update is for a requested track");
          let up = RequestUpdate::new(self.next_req.fetch_add(1, Ordering::Relaxed), *req, vec![MessageParameter::new_subscriber_priority(prio)]);
          let _ = utx.send(up);
          self.updates += 1;
          writeln!(self.prio_csv, "{}", gsmoq_rank::logs::priority_row(t_tick, &cat.track_names[i], prio))?;
        }
        Action::Keep { track: i, prio } => {
          writeln!(self.prio_csv, "{}", gsmoq_rank::logs::priority_row(t_tick, &cat.track_names[i], prio))?;
        }
      }
    }
    self.tracks_csv.flush()?;
    writeln!(self.loop_csv, "{:.6},{:.4},{:.4},{:.4}", t_tick, rank_ms, priority_ms, started.elapsed().as_secs_f64() * 1e3)?;
    if ctx.trace.is_some() && t0.elapsed().as_secs_f64() * ctx.fps as f64 >= ctx.n_frames() as f64 {
      return Ok(Flow::Done);
    }
    Ok(Flow::Continue)
  }

  fn finish(&mut self) -> Result<()> {
    self.prio_csv.flush()?;
    self.loop_csv.flush()?;
    if let Some(w) = &mut self.q_csv {
      w.flush()?;
    }
    info!("[client-ranked] {} priority updates", self.updates);
    self.subs.clear(); // the request tasks reset their streams: every FETCH still open is cancelled
    Ok(())
  }
}

#[cfg(test)]
mod tests {
  use super::{VisBox, ensure_same_tile_boxes, same_folder, tile_quality_files};

  /// The exported model's file name: unchanged without a variant, the box before the variant with one.
  #[test]
  fn tile_quality_file_names() {
    let spec = |dir, vb, variant| tile_quality_files(dir, "c/catalog.json", vb, variant).0;
    assert_eq!(spec(Some("d"), VisBox::Cell, None), "d/tile_model_online.json");
    assert_eq!(spec(Some("d"), VisBox::Extent, None), "d/tile_model_online_extent.json");
    assert_eq!(spec(Some("d"), VisBox::Cell, Some("cross_scene")), "d/tile_model_online_cross_scene.json");
    assert_eq!(spec(None, VisBox::Extent, Some("cross_scene")), "c/tile_model_online_extent_cross_scene.json");
  }

  #[test]
  fn tile_boxes_compared_exactly() {
    let cat = |max: f64| -> serde_json::Value {
      serde_json::from_str(&format!(r#"{{"tile_min_corners":[[0,0,0]],"tile_max_corners":[[1,1,{max}]]}}"#)).unwrap()
    };
    assert!(ensure_same_tile_boxes(&cat(1.0), &cat(1.0), VisBox::Cell).is_ok());
    assert!(ensure_same_tile_boxes(&cat(1.0), &cat(1.0000001), VisBox::Cell).is_err());
    let d = std::env::temp_dir();
    assert!(same_folder(d.to_str().unwrap(), d.join("a.json").to_str().unwrap()));
  }

  /// Track 0 is requested a second time: 900 bytes of it have arrived in all, the buffer holds 100. Counted by arrivals the
  /// track looked complete in the tick of its second request's answer. Track 1 is not requested and the buffer kept its first
  /// objects (40 bytes), which its next request skips.
  #[test]
  fn with_a_buffer_a_track_has_received_what_the_buffer_holds() {
    let subs = vec![Some((7, tokio::sync::mpsc::unbounded_channel().0)), None];
    let by_alias = std::collections::HashMap::from([(0, 900)]);
    assert_eq!(super::received(&subs, &by_alias, None), vec![900, 0]);
    assert_eq!(super::received(&subs, &by_alias, Some(&(vec![100, 40], vec![0, 40]))), vec![100, 40]);
  }
}

/// QUIC's initial rate (BBR's initial window over the initial RTT), bytes/s: the whole-tile budget until the relay's
/// first rate sample arrives.
fn initial_rate() -> f64 {
  predictors::link_rate::initial_bytes_per_s(moqtail::transport::connection::bbr_initial_window())
}
