//! Subscriber for catalog tracks (`-c moqsplat-view`): MoQSplat's priority loop, or tile priorities from a file or the
//! client tile quality model. No rendering: logs every arriving object; quality is rendered offline.
//!
//! - catalog (`--catalog`): one track `tile_g_0_0_L` per (group g, layer L)
//! - every `--loop-ms`, per group, at the current pose (MoQSplat Eq. 1):
//!   ΔP = W_d · max(0, 1 − min(D, D_max) / D_max) + W_a · max(0, cos θ)
//!   D = distance camera → group centroid, θ = angle between view direction and the direction to the centroid.
//!   Subscriber priority = round(255 · (1 − ΔP / (W_d + W_a))) (0 = most urgent).
//! - missing track: SUBSCRIBE; downloading: REQUEST_UPDATE when the priority changed; complete: nothing
//! - `--guard`: subscribe every track once and hold, so the relay caches all of it before viewers join
//! - writes `arrivals.csv`, `subscribes.csv`, `tracks.csv`, `priorities.csv` (priority in force per downloading track per tick), `client.json` (resolved delivery mode, buffer, known rate, start time in epoch ms; read by the scorers) to `--save-frame-dir`
//! - `--buffer-mb`: buffer limit and replacement (buffer.rs); `--delivery whole`: LTS-like whole tiles (whole_tile.rs)

use crate::buffer::ClientBuffer;
use crate::cli::{BwEstimator, Delivery, TileModelSource};
use crate::connection::MoqConnection;
use crate::nerf_trace::NeRfDatasetJson;
use crate::tile_model::{Plan, TileModel};
use crate::whole_tile::WholeTile;
use anyhow::Result;
use moqtail::model::common::location::Location;
use moqtail::model::common::tuple::{Tuple, TupleField};
use moqtail::model::control::constant::GroupOrder;
use moqtail::model::control::control_message::ControlMessage;
use moqtail::model::control::request_update::RequestUpdate;
use moqtail::model::control::subscribe::Subscribe;
use moqtail::model::error::StreamResetCode;
use moqtail::model::parameter::message_parameter::MessageParameter;
use moqtail::transport::control_stream_handler::ControlStreamHandler;
use moqtail::transport::data_stream_handler::RecvDataStream;
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::{Mutex, RwLock, mpsc};
use tracing::info;

pub struct MoqsplatConfig {
  pub catalog: String,
  pub trace: Option<String>,
  pub fps: u32,
  pub out_dir: String,
  pub namespace: String,
  pub guard: bool,
  pub loop_ms: u64,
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
  pub bw_estimator: BwEstimator,
  pub predict_horizon_s: f64,
  pub buffer_mb: f64,
  pub buffer_policy: crate::buffer::Policy,
  pub buffer_horizon_s: f64,
  pub known_mbps: f64,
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
fn delivery_priorities(
  mode: Delivery, window: usize, q: &[f64], cat: &Catalog, size: &[u64], track: &[usize], got: &[u64], asked: &[bool],
) -> Vec<Option<u8>> {
  let n = cat.track_names.len();
  let mut out = vec![None; n];
  let open: Vec<usize> = track.iter().copied().filter(|&i| got[i] < size[i]).collect();
  let rank_to_prio = |vals: Vec<(usize, f64)>, out: &mut Vec<Option<u8>>| {
    let mut v = vals;
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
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

/// `link_log.csv` every 50 ms: bytes QUIC received from the network, bytes the streams read from QUIC, bytes in completed
/// objects (cumulative), congestion window, RTT, lost packets: where received data waits (socket, QUIC, parser) when the
/// completed-object rate dips.
fn spawn_link_log(conn: Arc<moqtail::transport::connection::TransportConnection>, total: Arc<AtomicU64>, out_dir: &str, t0: Instant) -> Result<()> {
  let mut log = std::io::BufWriter::new(std::fs::File::create(format!("{out_dir}/link_log.csv"))?);
  writeln!(log, "t_s,udp_rx_bytes,stream_read_bytes,object_bytes,cwnd,rtt_ms,lost_packets")?;
  tokio::spawn(async move {
    let mut tick = tokio::time::interval(Duration::from_millis(50));
    loop {
      tick.tick().await;
      let Some(s) = conn.quic_stats() else { return };
      let _ = writeln!(
        log,
        "{:.3},{},{},{},{},{:.2},{}",
        t0.elapsed().as_secs_f64(),
        s.udp_rx.bytes,
        moqtail::transport::data_stream_handler::STREAM_BYTES_READ.load(Ordering::Relaxed),
        total.load(Ordering::Relaxed),
        s.path.cwnd,
        s.path.rtt.as_secs_f64() * 1e3,
        s.path.lost_packets
      );
      let _ = log.flush();
    }
  });
  Ok(())
}

pub async fn run(moq: MoqConnection, cfg: MoqsplatConfig) -> Result<()> {
  std::fs::create_dir_all(&cfg.out_dir)?;
  let cat: Catalog = serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(&cfg.catalog)?))?;
  let n = cat.track_names.len();
  let size: Vec<u64> = (0..n).map(|i| cat.track_bytes(i)).collect();
  let conn = moq.connection.clone();
  let t0 = Instant::now();
  let t0_epoch_ms = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_millis() as u64;
  let bw_kind = if cfg.guard { None } else { cfg.bw_estimator.kind() };
  let mut pose_src = crate::estimates::PoseSource::new(if cfg.guard { 0.0 } else { cfg.predict_horizon_s }, &cfg.out_dir)?;
  let cat_json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&cfg.catalog)?)?;
  let buf: Option<Arc<std::sync::Mutex<ClientBuffer>>> = if cfg.buffer_mb > 0.0 && !cfg.guard {
    if cfg.trace.is_none() {
      anyhow::bail!("--buffer-mb needs MOQ_TRACE_PATH");
    }
    let limit = (cfg.buffer_mb * 1e6 / cat.row_bytes as f64) as u64;
    Some(Arc::new(std::sync::Mutex::new(ClientBuffer::new(&cat_json, limit, cfg.buffer_policy, cfg.buffer_horizon_s, Some(&cfg.out_dir))?)))
  } else {
    None
  };
  use clap::ValueEnum;
  std::fs::write(
    format!("{}/client.json", cfg.out_dir),
    serde_json::json!({
      "delivery": cfg.delivery.to_possible_value().unwrap().get_name(),
      "buffer_mb": cfg.buffer_mb,
      "buffer_policy": cfg.buffer_policy.to_possible_value().unwrap().get_name(),
      "buffer_horizon_s": cfg.buffer_horizon_s,
      "known_mbps": cfg.known_mbps,
      "guard": cfg.guard,
      "t0_epoch_ms": t0_epoch_ms,
      "local_port": moq.local_port,
    })
    .to_string(),
  )?;
  let mut whole = if cfg.delivery == Delivery::Whole && !cfg.guard { Some(WholeTile::new(&cat_json, cfg.known_mbps)?) } else { None };

  // receive: every object of every track
  let got: Arc<RwLock<HashMap<u64, u64>>> = Arc::new(RwLock::new(HashMap::new()));
  let total = Arc::new(AtomicU64::new(0));
  let csv = Arc::new(Mutex::new(std::io::BufWriter::new(std::fs::File::create(format!("{}/arrivals.csv", cfg.out_dir))?)));
  writeln!(csv.lock().await, "t_s,track_alias,object,bytes,rows{}", if buf.is_some() { ",kept" } else { "" })?;
  // send time of each answered SUBSCRIBE, on the arrivals.csv clock
  let subs_csv = Arc::new(std::sync::Mutex::new(std::fs::File::create(format!("{}/subscribes.csv", cfg.out_dir))?));
  writeln!(subs_csv.lock().unwrap(), "t_s,request_id,track_alias,track")?;
  let track_of: Arc<RwLock<HashMap<u64, usize>>> = Arc::new(RwLock::new(HashMap::new()));
  let (c, got_c, total_c, csv_c, track_of_c, cat_c, buf_c) =
    (conn.clone(), got.clone(), total.clone(), csv.clone(), track_of.clone(), Arc::new(cat.clone()), buf.clone());
  tokio::spawn(async move {
    let pending = Arc::new(RwLock::new(BTreeMap::new()));
    while let Ok(stream) = c.accept_uni().await {
      let (got, total, csv, pending) = (got_c.clone(), total_c.clone(), csv_c.clone(), pending.clone());
      let (track_of, cat, buf) = (track_of_c.clone(), cat_c.clone(), buf_c.clone());
      tokio::spawn(async move {
        let h = RecvDataStream::new(stream, pending);
        let mut handler = &h;
        loop {
          let (next, obj) = handler.next_object().await;
          let Some(obj) = obj else { break };
          handler = next;
          let Some(p) = obj.payload else { continue };
          let mut t = t0.elapsed().as_secs_f64();
          *got.write().await.entry(obj.track_alias).or_insert(0) += p.len() as u64;
          total.fetch_add(p.len() as u64, Ordering::Relaxed);
          let track = track_of.read().await.get(&obj.track_alias).copied();
          let rows = match track {
            Some(i) => cat.rows_in_object(i, obj.location.object, p.len() as u64).to_string(),
            None => String::new(),
          };
          // buffer: kept or dropped, timed inside its lock so the log orders arrivals and evictions as they happened
          let kept = match (&buf, track) {
            (Some(b), Some(i)) => {
              let mut b = b.lock().unwrap();
              t = t0.elapsed().as_secs_f64();
              Some(b.on_object(t, i, obj.location.object, rows.parse().unwrap_or(0), p.len() as u64))
            }
            (Some(_), None) => Some(true),
            _ => None,
          };
          let kept = kept.map(|k| format!(",{}", k as u8)).unwrap_or_default();
          let _ = writeln!(csv.lock().await, "{:.6},{},{},{},{}{}", t, obj.track_alias, obj.location.object, p.len(), rows, kept);
        }
      });
    }
  });

  spawn_link_log(conn.clone(), total.clone(), &cfg.out_dir, t0)?;
  if let Some(k) = bw_kind {
    crate::estimates::spawn_bandwidth_reporter(total.clone(), k, &cfg.out_dir, t0)?;
  }

  // per track: request id, alias, priority, REQUEST_UPDATE sender (a task per subscription owns its request stream)
  let mut subs: Vec<Option<(u64, u64, u8, mpsc::UnboundedSender<RequestUpdate>)>> = (0..n).map(|_| None).collect();
  let mut next_req = 1u64;
  // SUBSCRIBE_OK replies arrive from per-subscription tasks: under a cap they queue behind data at the relay, so the loop must not wait
  let (stx, mut srx) = mpsc::unbounded_channel::<(usize, u64, u8, Result<(u64, ControlStreamHandler)>)>();
  let mut asked = vec![false; n]; // SUBSCRIBE sent
  let mut tracks_csv = std::fs::File::create(format!("{}/tracks.csv", cfg.out_dir))?;
  writeln!(tracks_csv, "track,name,track_alias,size_bytes")?;
  let ns = Tuple::from_utf8_path(&cfg.namespace);

  let trace: Option<NeRfDatasetJson> = match &cfg.trace {
    Some(p) => Some(serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(p)?))?),
    None => None,
  };
  let n_frames = trace.as_ref().map(|t| t.frames.len()).unwrap_or(1);
  let online: Option<TileModel> = match cfg.tile_model {
    TileModelSource::Online if !cfg.guard => {
      let spec = std::path::Path::new(&cfg.catalog).with_file_name("tile_model_online.json");
      let trace_path = cfg.trace.as_deref().ok_or_else(|| anyhow::anyhow!("--tile-model online needs MOQ_TRACE_PATH"))?;
      Some(TileModel::load(&spec.to_string_lossy(), &cfg.catalog, trace_path)?)
    }
    TileModelSource::Online | TileModelSource::File => None,
  };
  let pri: Option<Priorities> = if cfg.priorities.is_empty() || cfg.guard || online.is_some() {
    None
  } else {
    Some(serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(&cfg.priorities)?))?)
  };
  if pose_src.predicting() && (pri.is_some() || trace.is_none()) {
    anyhow::bail!("--predict-horizon-s needs a trace and --tile-model online or MoQSplat's Eq. 1: a --priorities file ranks at the true pose");
  }
  let mut q_csv = match &online {
    Some(_) => {
      let mut f = std::io::BufWriter::new(std::fs::File::create(format!("{}/q_hat.csv", cfg.out_dir))?);
      writeln!(f, "t_s,frame,tile,q_hat,prio,dir")?;
      Some(f)
    }
    None => None,
  };
  let mut prio_csv = if cfg.guard {
    None
  } else {
    let mut f = std::io::BufWriter::new(std::fs::File::create(format!("{}/priorities.csv", cfg.out_dir))?);
    writeln!(f, "t_s,track,priority")?;
    Some(f)
  };
  let mut future = (buf.is_some() && matches!(cfg.buffer_policy, crate::buffer::Policy::Quality | crate::buffer::Policy::Visibility))
    .then(|| crate::estimates::FuturePoses::new(cfg.buffer_horizon_s));
  if cfg.buffer_policy == crate::buffer::Policy::Quality && buf.is_some() && online.is_none() {
    anyhow::bail!("--buffer-policy quality needs --tile-model online");
  }
  let mut chosen: Vec<Option<usize>> = vec![None; cat.groups.len()]; // layer taken per tile, fixed once subscribed
  let mut tick = tokio::time::interval(Duration::from_millis(cfg.loop_ms));
  let mut updates = 0u64;
  let mut ticks = 0usize;
  loop {
    tick.tick().await;
    ticks += 1;
    let t_tick = t0.elapsed().as_secs_f64();
    let frame = ((t_tick * cfg.fps as f64) as usize).min(n_frames - 1);
    let mut got_now = got.read().await.clone();
    if let Some(b) = &buf {
      // buffer: evict, then a track's received count = bytes held now; an evicted track is unsubscribed (its request
      // task resets the stream) and counts as never requested, so its direction is picked again
      let evictable: Vec<bool> = subs.iter().map(Option::is_some).collect();
      let future_poses = match &mut future {
        Some(f) => f.at(&trace.as_ref().unwrap().frames, cfg.fps, frame),
        None => vec![],
      };
      let q_future: Option<Vec<f64>> = match (cfg.buffer_policy, &online) {
        (crate::buffer::Policy::Quality, Some(m)) => {
          let mut q = vec![0.0f64; cat.groups.len()];
          for p in &future_poses {
            for (qg, v) in q.iter_mut().zip(m.plan_at(&p.map(|r| r.map(|v| v as f64))).q) {
              *qg = qg.max(v);
            }
          }
          Some(q)
        }
        _ => None,
      };
      let mut b = b.lock().unwrap();
      for i in b.tick(t_tick, frame, trace.as_ref().unwrap(), &evictable, &future_poses, q_future.as_deref())? {
        subs[i] = None;
        asked[i] = false;
        chosen[i / cat.n_layers] = None;
        if let Some(w) = &mut whole {
          w.evicted(i);
        }
      }
      for (i, s) in subs.iter().enumerate() {
        if let Some(s) = s {
          got_now.insert(s.1, b.bytes_held(i));
        }
      }
    }
    let pose_now = match &trace {
      Some(t) => Some(pose_src.at(&t.frames, cfg.fps, frame)?),
      None => None,
    };
    let plan: Option<Plan> = match (&pri, &online) {
      (Some(p), _) => {
        let f = frame.min(p.prio.len() - 1);
        Some(Plan { q: p.q.get(f.min(p.q.len().saturating_sub(1))).cloned().unwrap_or_default(), prio: p.prio[f].clone(), dir: p.dir[f.min(p.dir.len() - 1)].clone() })
      }
      (None, Some(m)) => {
        // the model reads the trace pose as f64
        let pl = if pose_src.predicting() { m.plan_at(&pose_now.unwrap().map(|r| r.map(|v| v as f64))) } else { m.plan(frame) };
        if let Some(w) = &mut q_csv {
          let t = t0.elapsed().as_secs_f64();
          for g in 0..pl.q.len() {
            writeln!(w, "{:.6},{},{},{:e},{},{}", t, frame, g, pl.q[g], pl.prio[g], pl.dir[g])?;
          }
        }
        Some(pl)
      }
      _ => None,
    };
    let dprio: Option<Vec<Option<u8>>> = match &plan {
      Some(p) if cfg.delivery != Delivery::Rank => {
        let track: Vec<usize> =
          (0..cat.groups.len()).map(|g| g * cat.n_layers + chosen[g].unwrap_or(p.dir[g])).collect();
        let got_i: Vec<u64> =
          (0..n).map(|i| subs[i].as_ref().and_then(|s| got_now.get(&s.1).copied()).unwrap_or(0)).collect();
        Some(match (&mut whole, &trace) {
          (Some(w), Some(t)) => w.plan(&t.frames[frame].transform_matrix, t.camera_angle_x as f64, &p.prio, &size, &got_i),
          _ => delivery_priorities(cfg.delivery, cfg.window, &p.q, &cat, &size, &track, &got_i, &asked),
        })
      }
      _ => None,
    };
    while let Ok((i, req, prio, reply)) = srx.try_recv() {
      let (alias, mut rs) = reply?;
      writeln!(tracks_csv, "{},{},{},{}", i, cat.track_names[i], alias, size[i])?;
      let (utx, mut urx) = mpsc::unbounded_channel::<RequestUpdate>();
      tokio::spawn(async move {
        while let Some(up) = urx.recv().await {
          if rs.send(&ControlMessage::RequestUpdate(Box::new(up))).await.is_err() {
            break;
          }
          let _ = tokio::time::timeout(Duration::from_secs(2), rs.next_message()).await;
        }
        rs.reset_and_stop(StreamResetCode::Cancelled.to_u64()); // sender dropped (evicted, or the run ended): UNSUBSCRIBE
      });
      subs[i] = Some((req, alias, prio, utx)); // a priority changed since SUBSCRIBE goes out as REQUEST_UPDATE below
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
        .filter(|&i| asked[i] && !subs[i].as_ref().is_some_and(|s| got_now.get(&s.1).copied().unwrap_or(0) >= size[i]))
        .count();
      cap.saturating_sub(open)
    };
    let evictable: Vec<bool> = if buf.is_some() { subs.iter().map(Option::is_some).collect() } else { vec![] };
    let mut order: Vec<usize> = (0..n).collect();
    if let Some(p) = &plan {
      order.sort_by_key(|&i| p.prio[i / cat.n_layers]); // most urgent SUBSCRIBE first
    }
    for i in order {
      let (g, l) = (i / cat.n_layers, i % cat.n_layers);
      if let Some(p) = &plan {
        if *chosen[g].get_or_insert(p.dir[g]) != l {
          continue;
        }
      }
      let prio = match (&plan, &trace) {
        (Some(_), _) if dprio.is_some() => match dprio.as_ref().unwrap()[i] {
          Some(p) => p,
          None if subs[i].is_none() && !asked[i] => {
            chosen[g] = None; // not requested yet: the direction is picked when it is
            continue;
          }
          None => 255, // complete
        },
        (Some(p), _) => p.prio[g],
        (None, Some(_)) => priority(pose_now.as_ref().unwrap(), &cat.groups[g].centroid, cfg.w_d, cfg.w_a, cfg.d_max),
        (None, None) => 128,
      };
      match &mut subs[i] {
        None if asked[i] => {} // waiting for SUBSCRIBE_OK
        None if slots == 0 => {
          chosen[g] = None; // over the limit: the direction is picked when it goes out
        }
        None if buf.as_ref().is_some_and(|b| !b.lock().unwrap().admit(i, &evictable)) => {
          chosen[g] = None; // buffer full and this track would be the next victim
        }
        None => {
          if let Some(b) = &buf {
            b.lock().unwrap().on_subscribe(i);
          }
          if slots != usize::MAX {
            slots -= 1; // slots > 0 here
          }
          asked[i] = true;
          if let Some(w) = &mut prio_csv {
            writeln!(w, "{:.6},{},{}", t_tick, cat.track_names[i], prio)?;
          }
          let req = next_req;
          next_req += 1;
          // from the first object: the relay serves a late joiner the cached track
          let sub = Subscribe::new_absolute_start(
            req,
            ns.clone(),
            TupleField::from_utf8(&cat.track_names[i]),
            Location::new(0, 0),
            vec![
              MessageParameter::new_subscriber_priority(prio),
              MessageParameter::new_group_order(GroupOrder::Ascending),
              MessageParameter::new_forward(true),
            ],
          );
          // the guard can start before the publisher announced its namespace: retry for up to 60 s
          let (conn, stx, name, guard) = (conn.clone(), stx.clone(), cat.track_names[i].clone(), cfg.guard);
          let name_log = name.clone();
          let (track_of, subs_csv) = (track_of.clone(), subs_csv.clone());
          tokio::spawn(async move {
            let t_sub = t0.elapsed().as_secs_f64();
            let reply: Result<(u64, ControlStreamHandler)> = async {
              let mut tries = 0;
              loop {
                let (send, recv) = conn.open_bi().await?;
                let mut rs = ControlStreamHandler::new(send, recv);
                rs.send(&ControlMessage::Subscribe(Box::new(sub.clone()))).await.map_err(|e| anyhow::anyhow!("{:?}", e))?;
                match rs.next_message().await {
                  Ok(ControlMessage::SubscribeOk(m)) => return Ok((m.track_alias, rs)),
                  Ok(ControlMessage::RequestError(_)) if guard && tries < 60 => {
                    tries += 1;
                    tokio::time::sleep(Duration::from_secs(1)).await;
                  }
                  other => anyhow::bail!("SUBSCRIBE {}: {:?}", name, other),
                }
              }
            }
            .await;
            if let Ok((alias, _)) = &reply {
              track_of.write().await.insert(*alias, i); // before any data of this track is logged
              let _ = writeln!(subs_csv.lock().unwrap(), "{:.6},{},{},{}", t_sub, req, alias, name_log);
            }
            let _ = stx.send((i, req, prio, reply));
          });
        }
        Some((req, alias, old, utx)) => {
          // changed priority on a track still downloading: REQUEST_UPDATE
          if got_now.get(&*alias).copied().unwrap_or(0) < size[i] {
            if prio != *old {
              let up = RequestUpdate::new(next_req, *req, vec![MessageParameter::new_subscriber_priority(prio)]);
              next_req += 1;
              let _ = utx.send(up);
              *old = prio;
              updates += 1;
            }
            if let Some(w) = &mut prio_csv {
              writeln!(w, "{:.6},{},{}", t_tick, cat.track_names[i], *old)?;
            }
          }
        }
      }
    }
    tracks_csv.flush()?;
    csv.lock().await.flush()?; // the live viewer (edge/live_viewer.py) reads arrivals.csv while it grows
    let done = trace.is_some() && t0.elapsed().as_secs_f64() * cfg.fps as f64 >= n_frames as f64;
    if cfg.guard {
      let all = (0..n).all(|i| subs[i].as_ref().is_some_and(|s| got_now.get(&s.1).copied().unwrap_or(0) >= size[i]));
      if all {
        std::fs::write(format!("{}/READY", cfg.out_dir), b"")?;
      }
    } else if done {
      break;
    }
  }
  csv.lock().await.flush()?;
  if let Some(w) = &mut q_csv {
    w.flush()?;
  }
  if let Some(w) = &mut prio_csv {
    w.flush()?;
  }
  info!(
    "[moqsplat] trace done in {:.1} s: received {:.1} MB, {} priority updates",
    t0.elapsed().as_secs_f64(),
    total.load(Ordering::Relaxed) as f64 / 1e6,
    updates
  );
  drop(subs);
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::{priority, Catalog};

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
