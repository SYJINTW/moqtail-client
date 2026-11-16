//! VCUTS edge (`-c edge`): fetches tile tracks from the origin through an uncapped relay, keeps them, and sends each
//! subscriber the Gaussians the Python scheduler (`GS-MOQT/edge/scheduler.py`) picks for its latest pose.
//!
//! Connections: `--upstream` relay (origin tiles, namespace `mymoqtail`, tracks `tile_k_0_0_0`) and `--server` relay
//! (subscribers). On the subscriber relay the edge publishes namespace `edge`; a SUBSCRIBE for track `<sid>` starts that
//! subscriber's session: subscribe `pose/<sid>`/`pose`, then every tick ask the scheduler and send what it returns.
//! Delivery: one group per tick, up to `--streams` subgroups (one QUIC stream each, equal priority), batches of
//! `--batch` Gaussians dealt round-robin. Batch payload: pose_frame u32 (the newest pose object this sender had read when the tick was planned; the
//! client drops rows of a tile it evicted from batches older than the pose object that reported the eviction), count u32,
//! tiling hash u32 (`predictors::tiling_hash` of the server's tile offsets: the client checks it reads the same dataset),
//! count x u32 flat positions, then the rows: count x row bytes (codec raw) or one SPZ blob of the batch's Gaussians
//! (codec spz; self-contained, positions stay raw).
//! The relay's QUIC rate toward the viewer (`--bw-source relay`): track `rate/<sid>`, objects of `predictors::link_rate::LinkRate`.
//! Pose track objects (`client -c vcuts-view`): t f64, frame u32, c2w 16 x f32, fov_x f32, bytes_rx u64, client bandwidth
//! estimate f64 bytes/s (96 B; 88 B objects of older clients carry no estimate), then the client buffer report: full u32,
//! n u32, n x u32 tiles evicted since the previous pose object (`parse_report`; every one is forwarded to the selector,
//! `PoseState`). `--predict-base-s`: the selector gets
//! the viewport predictor's pose (libs/predictors, fed every pose object) instead of the latest one.
//! Spec: cs5262_tile_quic/dlapisgs-utility/.claude/spec_vcuts_moq.md; choices: GS-MOQT/.claude/vcuts_moq_decisions.md.

use crate::connection::MoqConnection;
use anyhow::{Context, Result};
use bytes::Bytes;
use moqtail::model::common::location::Location;
use moqtail::model::common::tuple::{Tuple, TupleField};
use moqtail::model::control::constant::GroupOrder;
use moqtail::model::control::control_message::ControlMessage;
use moqtail::model::control::publish_namespace::PublishNamespace;
use moqtail::model::control::subscribe::Subscribe;
use moqtail::model::control::subscribe_ok::SubscribeOk;
use moqtail::model::data::object::Object;
use moqtail::model::data::subgroup_header::SubgroupHeader;
use moqtail::model::data::subgroup_object::SubgroupObject;
use moqtail::model::parameter::message_parameter::MessageParameter;
use moqtail::transport::connection::TransportConnection;
use moqtail::transport::control_stream_handler::ControlStreamHandler;
use moqtail::transport::data_stream_handler::{HeaderInfo, RecvDataStream, SendDataStream};
use predictors::link_rate::LinkRate;
use predictors::viewport::{ErrorLog, PosePredictor};
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;
use tokio::sync::{Mutex, OnceCell, RwLock, mpsc, watch};
use tracing::{error, info, warn};
use crate::cli::CodecKind;

#[derive(Clone, Copy)]
pub enum Codec {
  Raw,
  Spz { sh1_bits: u8, sh_rest_bits: u8 },
}

impl Codec {
  pub fn new(kind: CodecKind, sh1_bits: u8, sh_rest_bits: u8) -> Self {
    match kind {
      CodecKind::Raw => Codec::Raw,
      CodecKind::Spz => Codec::Spz { sh1_bits, sh_rest_bits },
    }
  }
}

pub struct EdgeConfig {
  pub upstream: String,
  pub no_cert_validation: bool,
  pub transport: crate::cli::Transport,
  pub selector_sockets: Vec<String>,
  pub tick_ms: u64,
  pub streams: usize,
  pub batch: usize,
  pub row_bytes: usize,
  pub codec: Codec,
  pub log_dir: String,
  pub prefetch_all: bool,
  pub predict_base_s: f64,
  pub bw_source: crate::cli::BwSource,
}

const PUB_PRIO: u8 = 128;

/// Routes every object of a uni-stream to the receiver registered for its track alias. Long-lived streams (pose)
/// need objects as they arrive, so this hands over objects, not whole streams.
type Routes = Arc<Mutex<HashMap<u64, mpsc::UnboundedSender<Bytes>>>>;

/// Ends when the connection closes.
fn spawn_object_dispatcher(conn: Arc<TransportConnection>, routes: Routes) -> tokio::task::JoinHandle<()> {
  tokio::spawn(async move {
    let pending = Arc::new(RwLock::new(BTreeMap::new()));
    while let Ok(stream) = conn.accept_uni().await {
      let routes = routes.clone();
      let pending = pending.clone();
      tokio::spawn(async move {
        let h = RecvDataStream::new(stream, pending);
        let mut handler = &h;
        let mut tx: Option<mpsc::UnboundedSender<Bytes>> = None;
        loop {
          let (next, obj) = handler.next_object().await;
          let Some(obj) = obj else { break };
          handler = next;
          if tx.is_none() {
            // the stream can arrive before SUBSCRIBE_OK is processed: wait up to 2 s for the route
            for _ in 0..200 {
              tx = routes.lock().await.get(&obj.track_alias).cloned();
              if tx.is_some() {
                break;
              }
              tokio::time::sleep(Duration::from_millis(10)).await;
            }
            if tx.is_none() {
              warn!("[edge] no route for track_alias={}, dropping stream", obj.track_alias);
              return;
            }
          }
          if let Some(p) = obj.payload {
            let _ = tx.as_ref().unwrap().send(p);
          }
        }
      });
    }
    error!("[edge] relay connection closed: stopping");
    routes.lock().await.clear(); // every receiver (a tile load, a session) sees its channel close and stops
  })
}

async fn subscribe(
  conn: &Arc<TransportConnection>,
  routes: &Routes,
  ns: &str,
  track: &str,
  request_id: u64,
  from_start: bool,
) -> Result<(ControlStreamHandler, mpsc::UnboundedReceiver<Bytes>)> {
  let params = vec![
    MessageParameter::new_subscriber_priority(128),
    MessageParameter::new_group_order(GroupOrder::Ascending),
    MessageParameter::new_forward(true),
  ];
  let (tns, tname) = (Tuple::from_utf8_path(ns), TupleField::from_utf8(track));
  // from_start: another edge may have the track mid-transfer at the relay, which then replays its cache. Else only
  // objects published from now on (a pose is state: a replay of the old ones is stale input)
  let sub = if from_start {
    Subscribe::new_absolute_start(request_id, tns, tname, Location::new(0, 0), params)
  } else {
    Subscribe::new_latest_object(request_id, tns, tname, params)
  };
  let (rs, ok) = ControlStreamHandler::subscribe(conn, sub).await.map_err(|e| anyhow::anyhow!("SUBSCRIBE {}/{}: {}", ns, track, e))?;
  let (tx, rx) = mpsc::unbounded_channel();
  routes.lock().await.insert(ok.track_alias, tx);
  Ok((rs, rx))
}

/// Tiles fetched from the origin once, kept for the session, shared by every subscriber.
struct TileCache {
  conn: Arc<TransportConnection>,
  routes: Routes,
  tiles: Vec<OnceCell<Bytes>>, // PLY body (rows) of tile k
  row_bytes: usize,
  next_request_id: AtomicU64,
  log: std::sync::Mutex<moqtail::log::LogFile>,
  t0: Instant,
}

impl TileCache {
  async fn get(&self, k: usize) -> Result<&Bytes> {
    self.tiles[k]
      .get_or_try_init(|| async {
        let t = Instant::now();
        let track = format!("tile_{}_0_0_0", k);
        let id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        let (rs, mut rx) = subscribe(&self.conn, &self.routes, "mymoqtail", &track, id, true).await?;
        // the publisher sends the file as 1 MB objects on one stream, then closes the stream: collect until
        // the byte count in the PLY header is reached
        let mut buf: Vec<u8> = Vec::new();
        let mut body_range: Option<(usize, usize)> = None; // (body start, file end), once the header is complete
        let body = loop {
          let Some(p) = rx.recv().await else { anyhow::bail!("{}: channel closed", track) };
          buf.extend_from_slice(&p);
          if body_range.is_none()
            && let Some(end) = find(&buf, b"end_header\n")
          {
            let n = ply_vertex_count(&buf[..end]).ok_or_else(|| anyhow::anyhow!("{}: bad header", track))?;
            let body_start = end + b"end_header\n".len();
            body_range = Some((body_start, body_start + n * self.row_bytes));
          }
          if let Some((body_start, file_end)) = body_range
            && buf.len() >= file_end
          {
            break Bytes::copy_from_slice(&buf[body_start..]);
          }
        };
        drop(rs);
        writeln!(
          self.log.lock().unwrap(),
          "{:.4},{},{},{:.1}",
          self.t0.elapsed().as_secs_f64(),
          k,
          buf.len(),
          t.elapsed().as_secs_f64() * 1e3
        )?;
        Ok(body)
      })
      .await
  }
}

fn find(h: &[u8], n: &[u8]) -> Option<usize> {
  h.windows(n.len()).position(|w| w == n)
}

fn ply_vertex_count(header: &[u8]) -> Option<usize> {
  let s = std::str::from_utf8(header).ok()?;
  s.lines().find_map(|l| l.strip_prefix("element vertex ")?.trim().parse().ok())
}

/// Latest pose of one subscriber: t_client f64, frame u32, c2w 16 x f32, fov_x f32, bytes_rx u64, bandwidth estimate f64.
#[derive(Clone, Copy)]
struct Pose {
  t: f64,
  frame: u32,
  c2w: [f32; 16],
  fov_x: f32,
  bytes_rx: u64,
  /// client bandwidth estimate, bytes/s (0 = none)
  bw_est: f64,
  /// when it arrived here
  rx_at: Instant,
}

/// What the pose objects carry besides the pose: the latest pose, whether the client's buffer is full, and every tile it
/// evicted since the last tick (accumulated over all pose objects, handed to the selector once). One lock, so the pose
/// read and the evictions taken at a tick belong together. Pose objects come in frame order (the client sends them as one
/// subgroup on one stream, and the relay forwards a subgroup on one stream), which the client buffer's drop rule needs: a
/// batch stamped with a frame is planned after the selector read every report up to that frame.
#[derive(Default)]
struct PoseState {
  pose: Option<Pose>,
  full: bool,
  evicted: Vec<u32>,
}

fn c2w_rows(c: &[f32; 16]) -> [[f32; 4]; 4] {
  std::array::from_fn(|i| std::array::from_fn(|j| c[4 * i + j]))
}

fn parse_pose(p: &[u8]) -> Option<Pose> {
  if p.len() < 88 {
    return None;
  }
  let f = |i: usize| f32::from_le_bytes(p[i..i + 4].try_into().unwrap());
  let mut c2w = [0f32; 16];
  for (j, v) in c2w.iter_mut().enumerate() {
    *v = f(12 + 4 * j);
  }
  Some(Pose {
    t: f64::from_le_bytes(p[0..8].try_into().unwrap()),
    frame: u32::from_le_bytes(p[8..12].try_into().unwrap()),
    c2w,
    fov_x: f(76),
    bytes_rx: u64::from_le_bytes(p[80..88].try_into().unwrap()),
    bw_est: p.get(88..96).map_or(0.0, |b| f64::from_le_bytes(b.try_into().unwrap())),
    rx_at: Instant::now(),
  })
}

/// Client buffer report after the 96-byte pose: (full, evicted tiles); none for objects without it.
fn parse_report(p: &[u8]) -> Option<(bool, Vec<u32>)> {
  let u = |i: usize| u32::from_le_bytes(p[i..i + 4].try_into().unwrap());
  if p.len() < 104 {
    return None;
  }
  let n = u(100) as usize;
  if p.len() < 104 + 4 * n {
    return None;
  }
  Some((u(96) != 0, (0..n).map(|j| u(104 + 4 * j)).collect()))
}

pub async fn run(down: MoqConnection, cfg: EdgeConfig) -> Result<()> {
  std::fs::create_dir_all(&cfg.log_dir)?;
  let up = MoqConnection::establish(&cfg.upstream, cfg.no_cert_validation, cfg.transport).await?;
  let up_conn = up.connection.clone();
  let up_routes: Routes = Arc::new(Mutex::new(HashMap::new()));
  let mut up_closed = spawn_object_dispatcher(up_conn.clone(), up_routes.clone());

  // every selector at start-up: a dead one or one on another tiling fails here, not when its first viewer joins
  let (_, offsets) = selector_handshake(&cfg.selector_sockets[0], cfg.bw_source).await?;
  for path in &cfg.selector_sockets[1..] {
    let (_, offs) = selector_handshake(path, cfg.bw_source).await?;
    anyhow::ensure!(offs == offsets, "selector {path} serves another tiling than {}", cfg.selector_sockets[0]);
  }
  let n_tiles = offsets.len() - 1;
  info!("[edge] scheduler: {} tiles, {} Gaussians", n_tiles, offsets[n_tiles]);

  let t0 = Instant::now();
  let cache = Arc::new(TileCache {
    conn: up_conn,
    routes: up_routes,
    tiles: (0..n_tiles).map(|_| OnceCell::new()).collect(),
    row_bytes: cfg.row_bytes,
    next_request_id: AtomicU64::new(1),
    log: std::sync::Mutex::new({
      let mut f = moqtail::log::LogFile::create(format!("{}/origin_fetch.csv", cfg.log_dir))?;
      writeln!(f, "t_s,tile,bytes,fetch_ms")?;
      f
    }),
    t0,
  });
  let offsets = Arc::new(offsets);
  if cfg.prefetch_all {
    // warm cache before any subscriber: policies are then compared without origin fetch time (decisions item 14)
    let mut set = tokio::task::JoinSet::new();
    for k in 0..n_tiles {
      let cache = cache.clone();
      set.spawn(async move { cache.get(k).await.map(|b| b.len()) });
    }
    let mut total = 0usize;
    while let Some(r) = set.join_next().await {
      total += r??;
    }
    info!("[edge] prefetched {} tiles, {:.1} MB in {:.1} s", n_tiles, total as f64 / 1e6, t0.elapsed().as_secs_f64());
  }
  std::fs::write(format!("{}/READY", cfg.log_dir), b"ready\n")?;
  let cfg = Arc::new(cfg);

  let down_conn = down.connection.clone();
  let down_routes: Routes = Arc::new(Mutex::new(HashMap::new()));
  let mut down_closed = spawn_object_dispatcher(down_conn.clone(), down_routes.clone());
  let ns = PublishNamespace::new(0, Tuple::from_utf8_path("edge"), &[]);
  let (send, recv) = down_conn.open_bi().await?;
  let mut ns_stream = ControlStreamHandler::new(send, recv);
  ns_stream.send(&ControlMessage::PublishNamespace(Box::new(ns))).await.map_err(|e| anyhow::anyhow!("{:?}", e))?;
  match ns_stream.next_message().await {
    Ok(ControlMessage::RequestOk(_)) => info!("[edge] namespace `edge` published"),
    other => anyhow::bail!("PUBLISH_NAMESPACE edge: {:?}", other),
  }

  let alias_counter = Arc::new(AtomicU64::new(1));
  let request_ids = Arc::new(AtomicU64::new(1));
  // The server stops by returning, also on SIGTERM (run_round.py stops it so) and when a relay connection closes (every
  // receiver would wait forever for objects that cannot come any more): dropping the runtime drops the sessions, so
  // their log files are complete.
  let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
  loop {
    let accepted = tokio::select! {
      a = down_conn.accept_bi() => a,
      _ = sigterm.recv() => { info!("[edge] SIGTERM: stopping"); break; }
      _ = &mut up_closed => anyhow::bail!("relay connection closed"),
      _ = &mut down_closed => anyhow::bail!("relay connection closed"),
    };
    let (send, recv) = match accepted {
      Ok(s) => s,
      Err(e) => {
        info!("[edge] subscriber relay closed: {:?}", e);
        break;
      }
    };
    let (conn, routes, cache, offsets, cfg) =
      (down_conn.clone(), down_routes.clone(), cache.clone(), offsets.clone(), cfg.clone());
    let (alias_counter, request_ids) = (alias_counter.clone(), request_ids.clone());
    tokio::spawn(async move {
      let mut rs = ControlStreamHandler::new(send, recv);
      match rs.next_message().await {
        Ok(ControlMessage::Subscribe(m)) => {
          let sid = m.track_name.to_string();
          let alias = alias_counter.fetch_add(1, Ordering::Relaxed);
          if let Err(e) = rs.send_impl(&SubscribeOk::new(alias, vec![], vec![])).await {
            error!("[edge] SubscribeOk for {}: {:?}", sid, e);
            return;
          }
          info!("[edge] subscriber {} joined (track_alias={})", sid, alias);
          // the session lives as long as the subscription: the relay resets this request stream when the viewer
          // unsubscribes or leaves, also before its first pose (the session and its selector connection go with it)
          let ended = async {
            while rs.next_message().await.is_ok() {}
          };
          tokio::select! {
            r = session(&conn, &routes, &cache, &offsets, &cfg, &sid, alias, request_ids, t0) => {
              if let Err(e) = r {
                error!("[edge] session {} ended: {:?}", sid, e);
              }
            }
            _ = ended => info!("[edge] subscriber {} left", sid),
          }
          drop(rs);
        }
        Ok(other) => info!("[edge] unexpected request: {:?}", other),
        Err(e) => info!("[edge] request stream error: {:?}", e),
      }
    });
  }
  drop(up);
  Ok(())
}

const VIEWER_GONE: Duration = Duration::from_secs(3);

/// Version of the request layout (fixed part, then the client buffer report); edge/scheduler.py `REQUEST_VERSION`. Bump on any change.
const REQUEST_VERSION: u32 = 3;

/// Sent on connect: request layout version u32, then the fixed part's size u32, so the selector can refuse a different
/// version or a different --bw-in-request.
fn handshake(bw_source: crate::cli::BwSource) -> [u8; 8] {
  let mut h = [0u8; 8];
  h[..4].copy_from_slice(&REQUEST_VERSION.to_le_bytes());
  h[4..].copy_from_slice(&request_size(bw_source).to_le_bytes());
  h
}

/// Connects to a Gaussian selector: the handshake, then its tile offsets (n_tiles + 1 prefix sums of Gaussians per tile).
async fn selector_handshake(path: &str, bw_source: crate::cli::BwSource) -> Result<(UnixStream, Vec<u64>)> {
  async {
    let mut s = UnixStream::connect(path).await?;
    s.write_all(&handshake(bw_source)).await?;
    let n_tiles = s.read_u32_le().await.context("closed the handshake (its log says why)")? as usize;
    let mut offsets = vec![0u64; n_tiles + 1];
    for o in offsets.iter_mut() {
      *o = s.read_u64_le().await?;
    }
    Ok::<_, anyhow::Error>((s, offsets))
  }
  .await
  .with_context(|| format!("selector {path}"))
}

/// Bytes of the fixed part of one request to the Gaussian selector (edge/scheduler.py REQ / REQ_BW; the client buffer report follows it).
fn request_size(bw_source: crate::cli::BwSource) -> u32 {
  if bw_source == crate::cli::BwSource::None { 104 } else { 112 }
}

/// Smallest value over a sliding window: the report loop's round trip without the queueing in it (as BBR's min RTT).
struct WindowedMin {
  window: Duration,
  samples: std::collections::VecDeque<(Instant, f64)>,
}

impl WindowedMin {
  fn new(window: Duration) -> Self {
    Self { window, samples: std::collections::VecDeque::new() }
  }

  fn update(&mut self, now: Instant, v: f64) -> f64 {
    while self.samples.back().is_some_and(|&(_, b)| b >= v) {
      self.samples.pop_back();
    }
    self.samples.push_back((now, v));
    while self.samples.front().is_some_and(|&(t, _)| now.duration_since(t) > self.window) {
      self.samples.pop_front();
    }
    self.samples.front().map_or(v, |&(_, m)| m)
  }
}

/// QUIC's initial rate (BBR's initial window over the initial RTT) while no rate has arrived (0): the first tick's budget.
fn known_or_initial(bytes_per_s: f64) -> f64 {
  if bytes_per_s > 0.0 {
    return bytes_per_s;
  }
  predictors::link_rate::initial_bytes_per_s(moqtail::transport::connection::bbr_initial_window())
}

/// Subscribes to the relay's `rate/<sid>` track (relay `rate_track.rs`): the latest sample is on the returned channel,
/// every sample is logged to `<log_dir>/link_rate_<sid>.csv` with the time it arrived here. The returned stream handler
/// keeps the subscription open.
async fn subscribe_link_rate(
  conn: &Arc<TransportConnection>,
  routes: &Routes,
  request_id: u64,
  sid: &str,
  log_dir: &str,
  t0: Instant,
) -> Result<(ControlStreamHandler, watch::Receiver<Option<LinkRate>>)> {
  let (rs, mut rx) = subscribe(conn, routes, "rate", sid, request_id, false).await?;
  let mut log = moqtail::log::LogFile::create(format!("{}/link_rate_{}.csv", log_dir, sid))?;
  writeln!(log, "t_edge_s,{}", LinkRate::CSV_COLUMNS)?;
  let (tx, watch) = watch::channel(None);
  tokio::spawn(async move {
    while let Some(p) = rx.recv().await {
      let Some(r) = LinkRate::decode(&p) else { continue };
      let _ = writeln!(log, "{:.4},{}", t0.elapsed().as_secs_f64(), r.csv());
      let _ = tx.send(Some(r));
    }
  });
  Ok((rs, watch))
}

#[allow(clippy::too_many_arguments)]
async fn session(
  conn: &Arc<TransportConnection>,
  routes: &Routes,
  cache: &Arc<TileCache>,
  offsets: &Arc<Vec<u64>>,
  cfg: &EdgeConfig,
  sid: &str,
  alias: u64,
  request_ids: Arc<AtomicU64>,
  t0: Instant,
) -> Result<()> {
  let sid_num: u32 = sid.parse().map_err(|_| anyhow::anyhow!("track name {} is not a numeric sid", sid))?;
  let id = request_ids.fetch_add(1, Ordering::Relaxed);
  let (_pose_rs, mut pose_rx) = subscribe(conn, routes, &format!("pose/{}", sid), "pose", id, false).await?;
  let state = Arc::new(std::sync::Mutex::new(PoseState::default()));
  let _link_rate_rs;
  // the relay's rate track carries its RTT toward the viewer: needed for the rate (--bw-source relay), the prediction
  // horizon and the report loop round trip of every request
  let predict = cfg.predict_base_s > 0.0;
  let link_rate_w = {
    let id = request_ids.fetch_add(1, Ordering::Relaxed);
    match subscribe_link_rate(conn, routes, id, sid, &cfg.log_dir, t0).await {
      Ok((rs, w)) => {
        _link_rate_rs = rs;
        Some(w)
      }
      Err(e) if cfg.bw_source != crate::cli::BwSource::Relay => {
        warn!("[edge] no rate track from the relay: no relay-viewer RTT (prediction horizon, report loop): {:?}", e);
        None
      }
      Err(e) => return Err(e),
    }
  };
  // viewport predictor fed with every pose; its predictions scored once the pose of their target time arrives
  let pred = Arc::new(std::sync::Mutex::new((PosePredictor::new(), ErrorLog::new())));
  let mut err_log = if predict {
    let mut f = moqtail::log::LogFile::create(format!("{}/pose_error_{}.csv", cfg.log_dir, sid))?;
    writeln!(f, "t_made,t_target,t_true,pos_err,ang_err_deg")?;
    Some(f)
  } else {
    None
  };
  let (pred_c, state_c) = (pred.clone(), state.clone());
  let first_pose = Arc::new(tokio::sync::Notify::new());
  let first_pose_c = first_pose.clone();
  tokio::spawn(async move {
    while let Some(raw) = pose_rx.recv().await {
      if let Some(p) = parse_pose(&raw) {
        if let Some(f) = &mut err_log {
          let c = c2w_rows(&p.c2w);
          let rows = {
            let mut g = pred_c.lock().unwrap();
            g.0.push(p.t, &c);
            g.1.observe(p.t, &c)
          };
          for r in rows {
            let _ = writeln!(f, "{:.4},{:.4},{:.4},{:.5},{:.4}", r.t_made, r.t_target, r.t_true, r.pos_err, r.ang_err_deg);
          }
        }
        let mut g = state_c.lock().unwrap();
        if let Some((full, evicted)) = parse_report(&raw) {
          g.full = full;
          g.evicted.extend(evicted);
        }
        g.pose = Some(p);
        first_pose_c.notify_one();
      }
    }
  });

  let mut horizon_log = if predict {
    let mut f = moqtail::log::LogFile::create(format!("{}/predict_horizon_{}.csv", cfg.log_dir, sid))?;
    writeln!(f, "t_made,tick_s,rtt_server_relay_s,rtt_relay_viewer_s,horizon_s")?;
    Some(f)
  } else {
    None
  };
  let path = &cfg.selector_sockets[sid_num as usize % cfg.selector_sockets.len()];
  let (mut sched, _) = selector_handshake(path, cfg.bw_source).await?; // its offsets were checked at start-up (run)
  let n_tiles = offsets.len() - 1;

  let mut log = moqtail::log::LogFile::create(format!("{}/edge_ticks_{}.csv", cfg.log_dir, sid))?;
  // the server's own connection to the relay (QUIC congestion state at the tick: a slow ramp shows up here; datagrams
  // sent, against the relay's conn_log udp_rx_datagrams on the same wall clock, epoch_ms)
  writeln!(log, "t_s,group,pose_t,scheduler_ms,tile_wait_ms,write_ms,n_gaussians,bytes,queued_bytes,up_rtt_ms,up_cwnd,up_bw_bps,up_pacing_bps,up_lost,up_tx_datagrams,epoch_ms")?;
  // per tick: group u64, count u32, count x u32 flat positions, in send order (little endian)
  let mut pos_log = moqtail::log::LogFile::create(format!("{}/edge_positions_{}.bin", cfg.log_dir, sid))?;
  // the first tick fires when the first pose is here: a tick without a pose would delay the first Gaussians by a whole tick
  first_pose.notified().await;
  let mut tick = tokio::time::interval(Duration::from_millis(cfg.tick_ms));
  tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
  let mut group: u64 = 0;
  let backlog = WriteBacklog::new(MAX_TICKS_QUEUED);
  let (write_err_tx, mut write_err_rx) = tokio::sync::mpsc::unbounded_channel::<anyhow::Error>();
  let mut last_pose = (f64::NAN, Instant::now()); // (client time of the latest pose, when it arrived)
  let mut report_loop = WindowedMin::new(Duration::from_secs(10));
  let mut last_coded_bytes: u64 = 0; // payload bytes of the previous tick's batches, told to the selector (codec spz only; 0 = raw)
  loop {
    tick.tick().await;
    let (pose, full, evicted) = {
      let mut g = state.lock().unwrap();
      let Some(pose) = g.pose else { continue };
      (pose, g.full, std::mem::take(&mut g.evicted))
    };
    // the viewer sends a pose every frame: none for VIEWER_GONE means it left, so stop asking the Gaussian selector
    // and sending (otherwise the session ticks forever and loads the server for later viewers)
    if pose.t != last_pose.0 {
      last_pose = (pose.t, Instant::now());
    } else if last_pose.1.elapsed() > VIEWER_GONE {
      info!("[edge] subscriber {} sent no pose for {:?}: session ended", sid, VIEWER_GONE);
      return Ok(());
    }
    let ts = Instant::now();
    // round trips: server-relay (this connection's QUIC) and relay-viewer (the relay's, from its rate track)
    let rtt_server_relay = conn.rtt().as_secs_f64();
    let rtt_relay_viewer = link_rate_w.as_ref().and_then(|w| *w.borrow()).map(|r| r.rtt_s);
    // 0 until the relay's first sample: the selector then counts every unconfirmed byte as queued
    let loop_s = rtt_relay_viewer.map_or(0.0, |rv| report_loop.update(ts, rtt_server_relay + rv));
    let rtt_relay_viewer = rtt_relay_viewer.unwrap_or(0.0);
    let mut c2w = pose.c2w;
    if predict {
      // the viewer's time now (client clock of its latest pose + time since it arrived), plus the time a batch planned now
      // needs to reach it: the tick and both round trips
      let now_c = pose.t + pose.rx_at.elapsed().as_secs_f64();
      let horizon = cfg.predict_base_s + rtt_server_relay + rtt_relay_viewer;
      if let Some(f) = &mut horizon_log {
        let _ = writeln!(f, "{:.4},{:.4},{:.5},{:.5},{:.5}", now_c, cfg.predict_base_s, rtt_server_relay, rtt_relay_viewer, horizon);
      }
      let target = now_c + horizon;
      let mut g = pred.lock().unwrap();
      if let Some(p) = g.0.predict(target) {
        g.1.predicted(now_c, target, p);
        c2w = std::array::from_fn(|k| p[k / 4][k % 4]);
      }
    }
    let mut req = Vec::with_capacity(request_size(cfg.bw_source) as usize);
    req.extend_from_slice(&sid_num.to_le_bytes());
    req.extend_from_slice(&pose.t.to_le_bytes());
    req.extend_from_slice(&pose.bytes_rx.to_le_bytes());
    for v in c2w {
      req.extend_from_slice(&v.to_le_bytes());
    }
    req.extend_from_slice(&pose.fov_x.to_le_bytes());
    req.extend_from_slice(&last_coded_bytes.to_le_bytes());
    req.extend_from_slice(&loop_s.to_le_bytes());
    match cfg.bw_source {
      crate::cli::BwSource::None => {}
      crate::cli::BwSource::Client => req.extend_from_slice(&known_or_initial(pose.bw_est).to_le_bytes()),
      crate::cli::BwSource::Relay => {
        let bytes_per_s = link_rate_w.as_ref().and_then(|w| *w.borrow()).map_or(0.0, |r| r.bytes_per_s);
        req.extend_from_slice(&known_or_initial(bytes_per_s).to_le_bytes());
      }
    }
    req.extend_from_slice(&(full as u32).to_le_bytes());
    req.extend_from_slice(&(evicted.len() as u32).to_le_bytes());
    for k in &evicted {
      req.extend_from_slice(&k.to_le_bytes());
    }
    sched.write_all(&req).await?;
    last_coded_bytes = 0; // reported once
    let n = sched.read_u32_le().await? as usize;
    let mut idx = vec![0u8; n * 4];
    sched.read_exact(&mut idx).await?;
    let m = sched.read_u32_le().await? as usize;
    let mut vis = vec![0u8; m * 4];
    sched.read_exact(&mut vis).await?;
    let sched_ms = ts.elapsed().as_secs_f64() * 1e3;
    // prefetch tiles visible now, so later ticks find them cached
    for c in vis.chunks_exact(4) {
      let k = u32::from_le_bytes(c.try_into().unwrap()) as usize;
      if cache.tiles[k].get().is_none() {
        let cache = cache.clone();
        tokio::spawn(async move {
          if let Err(e) = cache.get(k).await {
            error!("[edge] fetch tile {}: {:?}", k, e);
          }
        });
      }
    }
    if n == 0 {
      continue;
    }
    let pos: Vec<u32> = idx.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();

    // build batches (waits for tiles not fetched yet)
    let tw = Instant::now();
    let mut tiles: Vec<Option<&Bytes>> = vec![None; n_tiles];
    for &p in &pos {
      let k = offsets.partition_point(|&o| o <= p as u64) - 1;
      if tiles[k].is_none() {
        tiles[k] = Some(cache.get(k).await?);
      }
    }
    let tiling = predictors::tiling_hash(offsets);
    let mut batches: Vec<Bytes> = Vec::with_capacity(n.div_ceil(cfg.batch));
    let mut spz_jobs = Vec::new();
    for chunk in pos.chunks(cfg.batch) {
      let mut b = Vec::with_capacity(predictors::BATCH_HEADER_BYTES + chunk.len() * (4 + cfg.row_bytes));
      b.extend_from_slice(&pose.frame.to_le_bytes());
      b.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
      b.extend_from_slice(&tiling.to_le_bytes());
      for p in chunk {
        b.extend_from_slice(&p.to_le_bytes());
      }
      let mut rows = Vec::with_capacity(chunk.len() * cfg.row_bytes);
      for &p in chunk {
        let k = offsets.partition_point(|&o| o <= p as u64) - 1;
        let j = (p as u64 - offsets[k]) as usize;
        let body = tiles[k].unwrap();
        rows.extend_from_slice(&body[j * cfg.row_bytes..(j + 1) * cfg.row_bytes]);
      }
      match cfg.codec {
        Codec::Raw => {
          b.extend_from_slice(&rows);
          batches.push(Bytes::from(b));
        }
        Codec::Spz { sh1_bits, sh_rest_bits } => {
          // SPZ rows are 59 f32 (little endian), as in the tile PLYs; encoded on the blocking pool, one batch per job
          spz_jobs.push(tokio::task::spawn_blocking(move || -> Result<Bytes> {
            let f: Vec<f32> = rows.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let blob = spz_sys::encode(&f, sh1_bits, sh_rest_bits).map_err(|e| anyhow::anyhow!(e))?;
            b.extend_from_slice(&blob);
            Ok(Bytes::from(b))
          }));
        }
      }
    }
    for j in spz_jobs {
      batches.push(j.await??);
    }
    let tile_wait_ms = tw.elapsed().as_secs_f64() * 1e3;

    // one group per tick; subgroup s gets batches s, s+T, s+2T, ... (round-robin in send order). The writes run in
    // their own task so the next tick starts on time; only a full backlog makes the tick wait.
    let bytes: usize = batches.iter().map(|b| b.len()).sum();
    let payload = bytes - predictors::BATCH_HEADER_BYTES * batches.len(); // what the client counts as received
    if let Ok(e) = write_err_rx.try_recv() {
      return Err(e);
    }
    let tw = Instant::now();
    let slot = backlog.reserve(bytes as u64).await;
    let write_ms = tw.elapsed().as_secs_f64() * 1e3;
    let queued_bytes = backlog.queued_bytes();
    let n_streams = cfg.streams.min(batches.len());
    let (conn_w, err_tx) = (conn.clone(), write_err_tx.clone());
    tokio::spawn(async move {
      if let Err(e) = write_group(conn_w, alias, group, n_streams, batches).await {
        let _ = err_tx.send(e);
      }
      drop(slot);
    });
    if matches!(cfg.codec, Codec::Spz { .. }) {
      last_coded_bytes = payload as u64;
    }
    let mut rec = Vec::with_capacity(12 + 4 * pos.len());
    rec.extend_from_slice(&group.to_le_bytes());
    rec.extend_from_slice(&(pos.len() as u32).to_le_bytes());
    for p in &pos {
      rec.extend_from_slice(&p.to_le_bytes());
    }
    pos_log.write_all(&rec)?;
    let up_stats = conn.quic_stats();
    let up = up_stats.path;
    writeln!(
      log,
      "{:.4},{},{:.4},{:.2},{:.2},{:.2},{},{},{},{:.2},{},{},{},{},{},{}",
      t0.elapsed().as_secs_f64(),
      group,
      pose.t,
      sched_ms,
      tile_wait_ms,
      write_ms,
      n,
      bytes,
      queued_bytes,
      up.rtt.as_secs_f64() * 1e3,
      up.cwnd,
      up.delivery_rate.unwrap_or(0),
      up.pacing_rate.unwrap_or(0),
      up.lost_packets,
      up_stats.udp_tx.datagrams,
      moqtail::log::epoch_ms()
    )?;
    group += 1;
  }
}

/// Ticks whose batches may be queued for writing at once; the tick that would exceed it waits (a slow link back-pressures
/// the decisions, a long one does not).
const MAX_TICKS_QUEUED: usize = 3;

/// Bounds the ticks still being written (permits) and counts their bytes.
struct WriteBacklog {
  permits: Arc<tokio::sync::Semaphore>,
  bytes: Arc<std::sync::atomic::AtomicU64>,
}

/// One tick's claim on the backlog; dropping it (the write finished) frees the permit and the bytes.
struct WriteSlot {
  _permit: tokio::sync::OwnedSemaphorePermit,
  bytes: Arc<std::sync::atomic::AtomicU64>,
  n: u64,
}

impl Drop for WriteSlot {
  fn drop(&mut self) {
    self.bytes.fetch_sub(self.n, std::sync::atomic::Ordering::Relaxed);
  }
}

impl WriteBacklog {
  fn new(max_ticks: usize) -> Self {
    Self { permits: Arc::new(tokio::sync::Semaphore::new(max_ticks)), bytes: Arc::default() }
  }

  /// Waits while `max_ticks` ticks are still being written.
  async fn reserve(&self, n: u64) -> WriteSlot {
    let permit = self.permits.clone().acquire_owned().await.expect("semaphore never closed");
    self.bytes.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    WriteSlot { _permit: permit, bytes: self.bytes.clone(), n }
  }

  fn queued_bytes(&self) -> u64 {
    self.bytes.load(std::sync::atomic::Ordering::Relaxed)
  }
}

/// Sends one tick's batches as one group on `n_streams` subgroups, batch i on subgroup i % n_streams.
async fn write_group(conn: Arc<TransportConnection>, alias: u64, group: u64, n_streams: usize, batches: Vec<Bytes>) -> Result<()> {
  let mut writers = Vec::with_capacity(n_streams);
  for s in 0..n_streams {
    let mine: Vec<Bytes> = batches.iter().skip(s).step_by(n_streams).cloned().collect();
    let conn = conn.clone();
    writers.push(tokio::spawn(async move {
      let stream = conn.open_uni().await?;
      let header = SubgroupHeader::new_with_explicit_id(alias, group, s as u64, Some(PUB_PRIO), true, true, true);
      let mut h = SendDataStream::new(Arc::new(Mutex::new(stream)), HeaderInfo::Subgroup { header }).await?;
      for (o, payload) in mine.into_iter().enumerate() {
        let obj = SubgroupObject { object_id: o as u64, properties: Some(vec![]), object_status: None, payload: Some(payload) };
        let object = Object::try_from_subgroup(obj, alias, group, Some(s as u64), Some(PUB_PRIO))?;
        h.send_object(&object, (o as u64).checked_sub(1)).await?; // delta-coded against the previous id
      }
      h.flush().await?;
      h.finish().await?;
      Ok::<(), anyhow::Error>(())
    }));
  }
  for w in writers {
    w.await??;
  }
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn windowed_min_keeps_the_smallest_until_it_leaves_the_window() {
    let t0 = Instant::now();
    let s = |x: u64| t0 + Duration::from_secs(x);
    let mut m = WindowedMin::new(Duration::from_secs(10));
    assert_eq!(m.update(s(0), 0.30), 0.30);
    assert_eq!(m.update(s(1), 0.20), 0.20);
    assert_eq!(m.update(s(2), 0.25), 0.20);
    assert_eq!(m.update(s(12), 0.40), 0.25); // 0.20 (t = 1) left the window, 0.25 (t = 2) is still in it
    assert_eq!(m.update(s(13), 0.50), 0.40);
  }

  fn pose_object(frame: u32, report: Option<(u32, &[u32])>) -> Vec<u8> {
    let mut p = vec![0u8; 96];
    p[8..12].copy_from_slice(&frame.to_le_bytes());
    if let Some((full, ev)) = report {
      p.extend_from_slice(&full.to_le_bytes());
      p.extend_from_slice(&(ev.len() as u32).to_le_bytes());
      for k in ev {
        p.extend_from_slice(&k.to_le_bytes());
      }
    }
    p
  }

  #[test]
  fn pose_object_with_report() {
    let p = pose_object(22, Some((1, &[4, 9])));
    assert_eq!(parse_pose(&p).unwrap().frame, 22);
    assert_eq!(parse_report(&p), Some((true, vec![4, 9])));
  }

  #[test]
  fn pose_object_without_report_or_cut_short() {
    assert_eq!(parse_report(&pose_object(0, None)), None);
    let mut p = pose_object(0, Some((0, &[1, 2, 3])));
    p.truncate(p.len() - 1);
    assert_eq!(parse_report(&p), None);
    assert_eq!(parse_report(&pose_object(0, Some((0, &[])))), Some((false, vec![])));
  }

  #[tokio::test]
  async fn backlog_waits_when_full_and_counts_bytes() {
    let b = WriteBacklog::new(2);
    let s1 = b.reserve(10).await;
    let _s2 = b.reserve(5).await;
    assert_eq!(b.queued_bytes(), 15);
    assert!(tokio::time::timeout(Duration::from_millis(50), b.reserve(1)).await.is_err());
    drop(s1);
    assert_eq!(b.queued_bytes(), 5);
    let _s3 = tokio::time::timeout(Duration::from_millis(50), b.reserve(7)).await.unwrap();
    assert_eq!(b.queued_bytes(), 12);
  }
}
