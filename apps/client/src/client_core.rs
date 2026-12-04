//! The client both delivery policies run on (`-c client-ranked`, `-c server-ranked`): trace, client buffer, clock, camera path
//! and pose source, bandwidth estimate, receive loop, arrival, subscribe and link logs, and the periodic loop. `main.rs`
//! opens the connection; `prepare` reads the trace and the catalog and builds the buffer before the policy connects, `run`
//! drives the session. A `DeliveryPolicy` supplies only what differs: how arriving objects map to tiles and Gaussians, and
//! what it asks of the server each loop turn (`policy/`).
//!
//! Each loop turn (every `--loop-ms`): the buffer evicts (`ClientBuffer::tick`); for a policy whose objects are batches
//! the evicted tiles wait for the next report (`BufferReport`, the policy's pose reporter takes it); the policy hears
//! which tracks went (`DeliveryPolicy::evicted`), then `DeliveryPolicy::tick`.
//! Writes `arrivals.csv` (`arrivals.rs`), `subscribes.csv`, `link_log.csv`, `bw_estimate.csv`, `pose_error.csv`,
//! `buffer.csv`, `evictions.csv`, and with `link_rate` `link_rate.csv` (the relay's QUIC rate toward this client).

use crate::arrivals::{ArrivalLog, Kept, Units};
use crate::buffer::{ClientBuffer, Policy, QualityScore, Unit};
use crate::tile_model::VisBox;
use crate::cli::{BwEstimator, Cli};
use crate::connection::MoqConnection;
use crate::estimates::PoseSource;
use crate::nerf_trace::NeRfDatasetJson;
use anyhow::{Context, Result};
use moqtail::model::common::tuple::{Tuple, TupleField};
use moqtail::model::control::constant::GroupOrder;
use moqtail::model::control::subscribe::Subscribe;
use moqtail::model::data::object::Object;
use moqtail::model::parameter::message_parameter::MessageParameter;
use moqtail::transport::control_stream_handler::ControlStreamHandler;
use moqtail::transport::connection::TransportConnection;
use moqtail::transport::data_stream_handler::{FetchRequest, HeaderInfo, RecvDataStream};
use predictors::link_rate::LinkRate;
use predictors::viewport::C2w;
use std::collections::BTreeMap;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::RwLock;
use tracing::info;

/// Settings of the core, one constructor for both commands (`from_cli`); a command refuses the flags it cannot use.
pub struct CoreConfig {
  pub trace: Option<String>,
  pub fps: u32,
  pub out_dir: String,
  /// the dataset's catalog: the buffer reads `row_bytes`, tile boxes and offsets from it
  pub catalog: String,
  pub loop_ms: u64,
  pub bw_estimator: BwEstimator,
  pub predict_base_s: f64,
  pub buffer_mb: f64,
  pub buffer_policy: Policy,
  pub buffer_unit: Unit,
  pub buffer_quality_score: QualityScore,
  pub buffer_quality_view_test: bool,
  pub visibility_box: VisBox,
  pub buffer_true_future_poses: bool,
  pub buffer_horizon_s: f64,
  /// render size (config render width x height): the buffer's in-view test
  pub width: u32,
  pub height: u32,
}

impl CoreConfig {
  pub fn from_cli(cli: &Cli) -> Self {
    Self {
      trace: std::env::var("MOQ_TRACE_PATH").ok(),
      fps: cli.fps,
      out_dir: cli.save_frame_dir.clone(),
      catalog: cli.catalog.clone(),
      loop_ms: cli.loop_ms,
      bw_estimator: cli.bw_estimator,
      predict_base_s: cli.predict_base_s,
      buffer_mb: cli.buffer_mb,
      buffer_policy: cli.buffer_policy,
      buffer_unit: cli.buffer_unit,
      buffer_quality_score: cli.buffer_quality_score,
      buffer_quality_view_test: cli.buffer_quality_view_test,
      visibility_box: cli.visibility_box,
      buffer_true_future_poses: cli.buffer_true_future_poses,
      buffer_horizon_s: cli.buffer_horizon_s,
      width: cli.width,
      height: cli.height,
    }
  }
}

/// The session as far as it can be set up before the policy connects: trace, buffer, tile offsets.
pub struct Prepared {
  cfg: CoreConfig,
  trace: Option<Arc<NeRfDatasetJson>>,
  /// `--catalog`, read once here for the buffer and the policy (None without `--catalog`)
  catalog: Option<Arc<serde_json::Value>>,
  buffer: Option<Arc<Mutex<ClientBuffer>>>,
  /// first Gaussian of each tile, then the total (the catalog's `index_offsets`); empty without a buffer
  tile_offsets: Arc<Vec<u64>>,
}

impl Prepared {
  pub fn cfg(&self) -> &CoreConfig {
    &self.cfg
  }

  /// For a batch policy to map flat positions to tiles; empty without a buffer.
  pub fn tile_offsets(&self) -> Arc<Vec<u64>> {
    self.tile_offsets.clone()
  }

  pub fn buffer(&self) -> Option<&Arc<Mutex<ClientBuffer>>> {
    self.buffer.as_ref()
  }

  pub fn catalog(&self) -> Result<&serde_json::Value> {
    self.catalog.as_deref().ok_or_else(|| anyhow::anyhow!("needs --catalog"))
  }
}

pub fn read_json(path: &str) -> Result<serde_json::Value> {
  Ok(serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(path).with_context(|| path.to_string())?))?)
}

/// The buffer's report for the server (batch policies): whether it is full and the tiles evicted since the last report.
#[derive(Clone)]
pub struct BufferReport(Option<Arc<Mutex<ClientBuffer>>>);

impl BufferReport {
  /// For the pose object of trace frame `frame` (see `ClientBuffer::take_report`); (false, none) without a buffer.
  pub fn take(&self, frame: u32) -> (bool, Vec<u32>) {
    match &self.0 {
      Some(b) => b.lock().unwrap().take_report(frame),
      None => (false, vec![]),
    }
  }
}

/// `subscribes.csv`: the send time of each answered SUBSCRIBE on the arrivals clock (seconds since `t0`; negative: before it),
/// the object it starts at and the bytes of the objects before it, which the client holds (both 0 unless the buffer kept the track's first objects).
#[derive(Clone)]
pub struct SubscribeLog(Arc<Mutex<moqtail::log::LogFile>>);

impl SubscribeLog {
  fn create(out_dir: &str) -> Result<Self> {
    let mut f = moqtail::log::LogFile::create(format!("{out_dir}/subscribes.csv"))?;
    writeln!(f, "{}", gsmoq_rank::logs::SUBSCRIBES)?;
    Ok(Self(Arc::new(Mutex::new(f))))
  }

  pub fn record(&self, t_s: f64, request_id: u64, track_alias: u64, track: &str, (from_object, held_bytes): (u64, u64)) {
    let row = gsmoq_rank::logs::subscribe_row(t_s, request_id, track_alias as usize, track, from_object, held_bytes);
    let _ = writeln!(self.0.lock().unwrap(), "{row}");
  }
}

/// What a policy sees of the session.
pub struct Ctx {
  pub conn: Arc<TransportConnection>,
  pub t0: Instant,
  pub fps: u32,
  /// period of the loop that calls `Policy::tick` (`--loop-ms`)
  pub loop_ms: u64,
  pub out_dir: String,
  pub trace: Option<Arc<NeRfDatasetJson>>,
  pub pose_src: PoseSource,
  pub buffer: Option<Arc<Mutex<ClientBuffer>>>,
  pub buffer_policy: Policy,
  pub report: BufferReport,
  pub subscribes: SubscribeLog,
  /// The FETCHes this client sent, by request id: a FETCH's data stream names only its request, and the receive loop
  /// gives its objects the track alias entered here (the client's own choice; a FETCH_OK carries none). Entered before
  /// the FETCH is sent, and kept: the stream of a cancelled FETCH can still arrive.
  pub fetches: Arc<RwLock<BTreeMap<u64, FetchRequest>>>,
  /// payload bytes that arrived (`Units::counted_bytes`)
  pub received: Arc<AtomicU64>,
  /// client bandwidth estimate, f64 bits of bytes/s (0 = none yet); None = `--bw-estimator off`
  pub bw_estimate: Option<Arc<AtomicU64>>,
  /// the relay's QUIC rate toward this client (`CoreConfig::link_rate`)
  pub link_rate: Arc<LinkRateCell>,
  /// this loop turn: seconds since `t0`, trace frame, turn number from 1
  pub t_tick: f64,
  pub frame: usize,
  pub ticks: usize,
}

impl Ctx {
  pub fn n_frames(&self) -> usize {
    self.trace.as_ref().map_or(1, |t| t.frames.len())
  }
}

#[derive(PartialEq)]
pub enum Flow {
  Continue,
  Done,
}

/// Reads the objects of the receive loop; shared with its tasks.
pub trait Decoder: Send + Sync {
  /// True: `decode` returns `Units::Batch` (server-ranked), else `Units::Track`. The arrival log's layout follows it.
  fn batches(&self) -> bool;
  /// None: the object carries nothing to count.
  fn decode(&self, obj: &Object) -> Option<Units>;
}

#[allow(async_fn_in_trait)]
pub trait DeliveryPolicy {
  /// Keys of `client.json` the policy adds to the core's (None: the core's only, as for the server-ranked methods).
  fn client_json(&self) -> Option<serde_json::Value> {
    None
  }
  fn decoder(&self) -> Arc<dyn Decoder>;
  /// Whether the policy reads the relay's QUIC rate toward this client (`Ctx::link_rate`); subscribed before the clock starts.
  fn link_rate(&self) -> bool {
    false
  }
  /// Once, with the clock running and the receive loop up.
  async fn start(&mut self, ctx: &Ctx) -> Result<()>;
  /// Per track or tile: may the buffer evict it now.
  fn evictable(&self) -> Vec<bool>;
  /// `--buffer-policy quality`: q̂ per tile over `poses`, their mean or their best as `score` says; `view_test` false: no frustum gate in q̂.
  fn tile_quality(&self, _poses: &[C2w], _score: QualityScore, _view_test: bool) -> Option<Vec<f64>> {
    None
  }
  /// The buffer evicted these tracks (tiles) this turn.
  fn evicted(&mut self, tracks: &[usize]);
  async fn tick(&mut self, ctx: &mut Ctx) -> Result<Flow>;
  fn finish(&mut self) -> Result<()> {
    Ok(())
  }
}

/// `link_log.csv` every 50 ms: bytes QUIC received from the network, bytes the streams read from QUIC, bytes in completed
/// objects (cumulative), congestion window, RTT, lost packets: where received data waits (socket, QUIC, parser) when the
/// completed-object rate dips.
fn spawn_link_log(conn: Arc<TransportConnection>, total: Arc<AtomicU64>, out_dir: &str, t0: Instant) -> Result<()> {
  let mut log = std::io::BufWriter::new(moqtail::log::LogFile::create(format!("{out_dir}/link_log.csv"))?);
  writeln!(log, "t_s,udp_rx_bytes,stream_read_bytes,object_bytes,cwnd,rtt_ms,lost_packets")?;
  tokio::spawn(async move {
    let mut tick = tokio::time::interval(Duration::from_millis(50));
    loop {
      tick.tick().await;
      let s = conn.quic_stats();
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

/// The buffer's verdict on an arrival.
fn keep(buffer: &mut ClientBuffer, t: f64, units: &Units) -> Kept {
  match units {
    Units::Track { track: Some(i), object, rows, bytes, .. } => Kept::Track(buffer.on_object(t, *i, *object, *rows, *bytes)),
    Units::Track { track: None, .. } => Kept::Track(true),
    Units::Batch { pose_frame, tiles, .. } => {
      let mut rows: BTreeMap<usize, u64> = BTreeMap::new();
      for &k in tiles {
        *rows.entry(k).or_insert(0) += 1;
      }
      let kept: BTreeMap<usize, bool> = rows.iter().map(|(&k, &r)| (k, buffer.on_rows(t, k, *pose_frame, r))).collect();
      Kept::Batch(tiles.iter().map(|k| kept[k]).collect())
    }
  }
}

/// The relay's QUIC rate toward this client: the track's alias once subscribed, the latest rate (f64 bits, bytes/s; 0 = none
/// yet) and its log.
pub struct LinkRateCell {
  alias: AtomicU64,
  bytes_per_s: AtomicU64,
  log: Mutex<Option<moqtail::log::LogFile>>,
}

impl LinkRateCell {
  fn new() -> Self {
    Self { alias: AtomicU64::new(u64::MAX), bytes_per_s: AtomicU64::new(0), log: Mutex::new(None) }
  }

  /// bytes/s; 0 until the first sample
  pub fn bytes_per_s(&self) -> f64 {
    f64::from_bits(self.bytes_per_s.load(Ordering::Relaxed))
  }

  /// true if `obj` is a sample of the rate track (taken), false for any other track
  fn take(&self, obj: &Object, t0: Instant) -> bool {
    if obj.track_alias != self.alias.load(Ordering::Relaxed) {
      return false;
    }
    if let Some(r) = obj.payload.as_deref().and_then(LinkRate::decode) {
      self.bytes_per_s.store(r.bytes_per_s.to_bits(), Ordering::Relaxed);
      if let Some(f) = self.log.lock().unwrap().as_mut() {
        let _ = writeln!(f, "{:.4},{}", t0.elapsed().as_secs_f64(), r.csv());
      }
    }
    true
  }
}

/// SUBSCRIBE `rate/self.<random id>` (the relay keys the track by name: the id is unique across hosts); the returned
/// handler keeps the subscription open.
async fn subscribe_link_rate(conn: &Arc<TransportConnection>, cell: &LinkRateCell, out_dir: &str) -> Result<ControlStreamHandler> {
  let track = format!("{}{}", predictors::names::RATE_SELF_PREFIX, uuid::Uuid::new_v4().simple());
  let mut f = moqtail::log::LogFile::create(format!("{out_dir}/link_rate.csv"))?;
  writeln!(f, "t_s,{}", LinkRate::CSV_COLUMNS)?;
  *cell.log.lock().unwrap() = Some(f);
  let sub = Subscribe::new_latest_object(
    1 << 40, // far above the policy's request ids, which count from 1
    Tuple::from_utf8_path(predictors::names::RATE_NAMESPACE),
    TupleField::from_utf8(&track),
    vec![
      MessageParameter::new_subscriber_priority(0),
      MessageParameter::new_group_order(GroupOrder::Ascending),
      MessageParameter::new_forward(true),
    ],
  );
  let (rs, ok) = ControlStreamHandler::subscribe(conn, sub).await.map_err(|e| anyhow::anyhow!("SUBSCRIBE rate/{track}: {e}"))?;
  cell.alias.store(ok.track_alias, Ordering::Relaxed);
  Ok(rs)
}

fn spawn_receive_loop(
  conn: Arc<TransportConnection>, decoder: Arc<dyn Decoder>, received: Arc<AtomicU64>, buffer: Option<Arc<Mutex<ClientBuffer>>>,
  log: Arc<tokio::sync::Mutex<ArrivalLog>>, t0: Instant, link_rate: Arc<LinkRateCell>, pending: Arc<RwLock<BTreeMap<u64, FetchRequest>>>,
) {
  tokio::spawn(async move {
    while let Ok(stream) = conn.accept_uni().await {
      let (decoder, received, buffer, log, pending, link_rate) =
        (decoder.clone(), received.clone(), buffer.clone(), log.clone(), pending.clone(), link_rate.clone());
      tokio::spawn(async move {
        let h = RecvDataStream::new(stream, pending);
        let mut handler = &h;
        // whether the stream answers a FETCH: its objects then carry an alias of this client's choice, which may equal the
        // alias the relay gave the rate track
        let mut fetched = None;
        loop {
          let (next, obj) = handler.next_object().await;
          let Some(obj) = obj else { break };
          handler = next;
          if fetched.is_none() {
            fetched = Some(matches!(h.get_header_info().await, Some(HeaderInfo::Fetch { .. })));
          }
          if fetched == Some(false) && link_rate.take(&obj, t0) {
            continue;
          }
          let Some(units) = decoder.decode(&obj) else { continue };
          received.fetch_add(units.counted_bytes(), Ordering::Relaxed);
          let mut t_us = t0.elapsed().as_micros() as u64;
          // timed inside the buffer's lock, so arrival and eviction times are consistent (rows of parallel streams may still be
          // written out of time order)
          let kept = match &buffer {
            Some(b) => {
              let mut b = b.lock().unwrap();
              t_us = t0.elapsed().as_micros() as u64;
              keep(&mut b, t_us as f64 / 1e6, &units)
            }
            None => Kept::All,
          };
          log.lock().await.record(t_us, &units, &kept);
        }
      });
    }
  });
}

/// The buffer and the catalog's tile offsets; None without `--buffer-mb`.
fn build_buffer(cfg: &CoreConfig, cat: Option<&serde_json::Value>, has_trace: bool) -> Result<Option<(Arc<Mutex<ClientBuffer>>, Vec<u64>)>> {
  if cfg.buffer_mb <= 0.0 {
    return Ok(None);
  }
  anyhow::ensure!(has_trace, "--buffer-mb needs MOQ_TRACE_PATH");
  let cat = cat.ok_or_else(|| anyhow::anyhow!("--buffer-mb needs --catalog"))?;
  let row_bytes = cat["row_bytes"].as_u64().ok_or_else(|| anyhow::anyhow!("catalog row_bytes"))?;
  let limit = (cfg.buffer_mb * 1e6 / row_bytes as f64) as u64;
  let offsets: Vec<u64> = serde_json::from_value(cat["index_offsets"].clone())?;
  let mut buffer = ClientBuffer::new(cat, limit, cfg.buffer_policy, cfg.buffer_quality_score, cfg.buffer_horizon_s, (cfg.width, cfg.height), Some(&cfg.out_dir), cfg.visibility_box)?;
  buffer.set_unit(cfg.buffer_unit)?;
  Ok(Some((Arc::new(Mutex::new(buffer)), offsets)))
}

/// Creates the output folder, reads the trace, builds the buffer (before the policy subscribes to anything).
pub fn prepare(cfg: CoreConfig) -> Result<Prepared> {
  std::fs::create_dir_all(&cfg.out_dir)?;
  let trace: Option<Arc<NeRfDatasetJson>> = match &cfg.trace {
    Some(p) => Some(Arc::new(serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(p)?))?)),
    None => None,
  };
  let catalog = if cfg.catalog.is_empty() { None } else { Some(Arc::new(read_json(&cfg.catalog)?)) };
  let (buffer, offsets) = match build_buffer(&cfg, catalog.as_deref(), trace.is_some())? {
    Some((b, o)) => (Some(b), o),
    None => (None, vec![]),
  };
  Ok(Prepared { cfg, trace, catalog, buffer, tile_offsets: Arc::new(offsets) })
}

/// The buffer's eviction step of a loop turn. Batch policies: the evicted tiles wait for the next report, and the rows
/// of those tiles that arrive meanwhile are dropped. The policy hears which tracks went.
fn evict<P: DeliveryPolicy>(
  policy: &mut P, buffer: &std::sync::Mutex<ClientBuffer>, t0: Instant, frame: usize, trace: &NeRfDatasetJson, poses: &[C2w],
  quality: Option<(QualityScore, bool)>, batches: bool,
) -> Result<()> {
  // before the lock: every receive task waits on it
  let scored = Instant::now();
  let q = quality.and_then(|(s, view_test)| policy.tile_quality(poses, s, view_test));
  let score_s = scored.elapsed().as_secs_f64();
  let evictable = policy.evictable();
  let evicted = {
    let mut b = buffer.lock().unwrap();
    b.set_score_s(score_s);
    // timed inside the lock, so evictions.csv and arrivals.csv times are consistent with what the buffer held
    let evicted = b.tick(t0.elapsed().as_secs_f64(), frame, trace, &evictable, poses, q.as_deref())?;
    if batches {
      b.hold_until_reported(&evicted);
    }
    evicted
  };
  policy.evicted(&evicted);
  Ok(())
}

pub async fn run<P: DeliveryPolicy>(moq: MoqConnection, prepared: Prepared, mut policy: P) -> Result<()> {
  let Prepared { cfg, trace, buffer, .. } = prepared;
  let mut future = buffer.as_ref().and_then(|_| crate::buffer::future_poses_for(cfg.buffer_policy, cfg.buffer_horizon_s, cfg.buffer_true_future_poses));
  // before the clock: the policy then starts as soon as the others; the rate track's objects wait in accept_uni until the
  // receive loop, which knows the track's alias by then
  let link_rate = Arc::new(LinkRateCell::new());
  let _link_rate_sub =
    if policy.link_rate() { Some(subscribe_link_rate(&moq.connection, &link_rate, &cfg.out_dir).await?) } else { None };
  let t0 = Instant::now();
  let t0_epoch_ms = moqtail::log::epoch_ms();
  {
    // every client: a relay port serves one viewer per replay, and the checks tell its connections apart by local_port
    use clap::ValueEnum;
    let mut j = policy.client_json().unwrap_or_else(|| serde_json::json!({}));
    j["buffer_mb"] = cfg.buffer_mb.into();
    j["buffer_policy"] = cfg.buffer_policy.to_possible_value().unwrap().get_name().into();
    j["buffer_unit"] = cfg.buffer_unit.to_possible_value().unwrap().get_name().into();
    j["buffer_true_future_poses"] = cfg.buffer_true_future_poses.into();
    j["buffer_quality_score"] = if cfg.buffer_policy.uses_quality() { cfg.buffer_quality_score.to_possible_value().unwrap().get_name().into() } else { serde_json::Value::Null };
    j["visibility_box"] = cfg.visibility_box.to_possible_value().unwrap().get_name().into();
    j["buffer_quality_view_test"] = if cfg.buffer_policy.uses_quality() { cfg.buffer_quality_view_test.into() } else { serde_json::Value::Null };
    j["buffer_horizon_s"] = cfg.buffer_horizon_s.into();
    j["t0_epoch_ms"] = t0_epoch_ms.into();
    j["local_port"] = moq.local_port.into();
    // off the runtime thread: the run disk is often saturated, and the receive loop starts right after (readers wait for the file)
    let path = format!("{}/client.json", cfg.out_dir);
    tokio::task::spawn_blocking(move || {
      if let Err(e) = std::fs::write(&path, j.to_string()) {
        tracing::error!("{path}: {e}");
      }
    });
  }
  let received = Arc::new(AtomicU64::new(0));
  let decoder = policy.decoder();
  let log = Arc::new(tokio::sync::Mutex::new(ArrivalLog::new(&cfg.out_dir, decoder.batches(), buffer.is_some())?));
  let conn = moq.connection.clone();
  let fetches = Arc::new(RwLock::new(BTreeMap::new()));
  spawn_receive_loop(conn.clone(), decoder.clone(), received.clone(), buffer.clone(), log.clone(), t0, link_rate.clone(), fetches.clone());
  spawn_link_log(conn.clone(), received.clone(), &cfg.out_dir, t0)?;
  let bw_estimate = match cfg.bw_estimator.kind() {
    Some(k) => Some(crate::estimates::spawn_bandwidth_reporter(received.clone(), k, &cfg.out_dir, t0)?),
    None => None,
  };
  let mut ctx = Ctx {
    conn,
    t0,
    fps: cfg.fps,
    loop_ms: cfg.loop_ms,
    out_dir: cfg.out_dir.clone(),
    trace,
    pose_src: PoseSource::new(cfg.predict_base_s, &cfg.out_dir)?,
    report: BufferReport(buffer.clone()),
    buffer,
    buffer_policy: cfg.buffer_policy,
    subscribes: SubscribeLog::create(&cfg.out_dir)?,
    fetches,
    received,
    bw_estimate,
    link_rate,
    t_tick: 0.0,
    frame: 0,
    ticks: 0,
  };
  policy.start(&ctx).await?;

  let mut tick = tokio::time::interval(Duration::from_millis(cfg.loop_ms));
  let mut prev_end = tokio::time::Instant::now();
  loop {
    let due = tick.tick().await;
    ctx.ticks += 1;
    ctx.t_tick = t0.elapsed().as_secs_f64();
    ctx.frame = ((ctx.t_tick * cfg.fps as f64) as usize).min(ctx.n_frames() - 1);
    if let (Some(b), Some(trace)) = (&ctx.buffer, &ctx.trace) {
      let poses = future.as_mut().map_or(vec![], |f| f.at(&trace.frames, cfg.fps, ctx.frame));
      evict(&mut policy, b, t0, ctx.frame, trace, &poses, cfg.buffer_policy.uses_quality().then_some((cfg.buffer_quality_score, cfg.buffer_quality_view_test)), decoder.batches())?;
    }
    let flow = policy.tick(&mut ctx).await?;
    log.lock().await.flush();
    // this loop runs on the main thread, where the freeze log's worker counters cannot see it; from the previous tick's
    // end when the loop is behind its period, so catch-up ticks read their own work, not the backlog
    let now = tokio::time::Instant::now();
    moqtail::log::note_tick_late(now - due.max(prev_end));
    prev_end = now;
    if flow == Flow::Done {
      break;
    }
  }
  policy.finish()?;
  info!("[client] trace done in {:.1} s: received {:.1} MB", t0.elapsed().as_secs_f64(), ctx.received.load(Ordering::Relaxed) as f64 / 1e6);
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;

  struct Stub {
    evicted: Vec<usize>,
  }

  impl DeliveryPolicy for Stub {
    fn decoder(&self) -> Arc<dyn Decoder> {
      unreachable!()
    }
    async fn start(&mut self, _: &Ctx) -> Result<()> {
      Ok(())
    }
    fn evictable(&self) -> Vec<bool> {
      vec![true; 2]
    }
    fn evicted(&mut self, tracks: &[usize]) {
      self.evicted.extend_from_slice(tracks);
    }
    async fn tick(&mut self, _: &mut Ctx) -> Result<Flow> {
      Ok(Flow::Done)
    }
  }

  fn two_tile_buffer(limit: u64) -> ClientBuffer {
    let cat = serde_json::json!({"row_bytes": 236, "index_offsets": [0, 10, 20], "n_layers": 1,
      "tile_min_corners": [[0.0,0.0,0.0],[0.0,0.0,0.0]], "tile_max_corners": [[1.0,1.0,1.0],[1.0,1.0,1.0]],
      "track_names": ["a", "b"], "groups": [{"centroid": [0.0,0.0,0.0]}, {"centroid": [0.0,0.0,0.0]}]});
    ClientBuffer::new(&cat, limit, Policy::Lru, QualityScore::Max, 1.0, (1600, 1600), None, VisBox::Cell).unwrap()
  }

  fn trace() -> NeRfDatasetJson {
    serde_json::from_str(r#"{"camera_angle_x": 1.0, "frames": [{"transform_matrix": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}]}"#).unwrap()
  }

  #[test]
  fn evictions_reach_the_policy() {
    let b = std::sync::Mutex::new(two_tile_buffer(5));
    keep(&mut b.lock().unwrap(), 0.0, &batch(0, vec![0, 0, 0, 1, 1, 1, 1]));
    let mut stub = Stub { evicted: vec![] };
    evict(&mut stub, &b, Instant::now() - Duration::from_millis(100), 0, &trace(), &[], None, false).unwrap();
    assert!(!stub.evicted.is_empty());
  }

  #[test]
  fn batch_policy_evictions_wait_for_the_report() {
    let b = std::sync::Mutex::new(two_tile_buffer(8));
    keep(&mut b.lock().unwrap(), 0.0, &batch(0, vec![0, 0, 0, 0, 1, 1]));
    let mut stub = Stub { evicted: vec![] };
    evict(&mut stub, &b, Instant::now() - Duration::from_millis(100), 0, &trace(), &[], None, true).unwrap();
    assert_eq!(stub.evicted, vec![0]);
    let tile = 0;
    // rows of the evicted tile arriving before the report are dropped, the other tile's are kept
    let Kept::Batch(k) = keep(&mut b.lock().unwrap(), 0.2, &batch(0, vec![tile, 1 - tile])) else { panic!() };
    assert_eq!(k, vec![false, true]);
    let (_, report) = b.lock().unwrap().take_report(3);
    assert_eq!(report, vec![tile as u32]);
    let Kept::Batch(k) = keep(&mut b.lock().unwrap(), 0.3, &batch(2, vec![tile])) else { panic!() }; // planned before the report
    assert_eq!(k, vec![false]);
    let Kept::Batch(k) = keep(&mut b.lock().unwrap(), 0.3, &batch(3, vec![tile])) else { panic!() };
    assert_eq!(k, vec![true]);
  }

  fn batch(pose_frame: u32, tiles: Vec<usize>) -> Units {
    let n = tiles.len();
    Units::Batch { pose_frame, positions: (0..n as u32).collect(), tiles, group: 0, subgroup: 0, object: 0, bytes: (predictors::BATCH_HEADER_BYTES + 4 * n) as u64 }
  }

  #[test]
  fn a_batch_reaches_the_buffer_once_per_tile() {
    let mut b = two_tile_buffer(100);
    let Kept::Batch(k) = keep(&mut b, 0.1, &batch(0, vec![0, 0, 1])) else { panic!() };
    assert_eq!(k, vec![true, true, true]);
    assert_eq!(b.bytes_held(0) + b.bytes_held(1), 3 * 236);
  }

  #[test]
  fn counted_bytes_exclude_the_batch_header() {
    assert_eq!(batch(0, vec![0, 1]).counted_bytes(), 8); // the two positions
    let t = Units::Track { track: None, alias: 1, object: 0, rows: 0, bytes: 100 };
    assert_eq!(t.counted_bytes(), 100);
  }
}
