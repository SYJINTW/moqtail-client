// Copyright 2025 The MOQtail Authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use crate::cli::DeliveryMode;
use crate::connection::MoqConnection;
use crate::send_policy::{self, SendPolicy};
use crate::utils::should_log;
use anyhow::Result;
use bytes::Bytes;
use moqtail::model::common::reason_phrase::ReasonPhrase;
use moqtail::model::common::location::Location;
use moqtail::model::control::fetch::Fetch;
use moqtail::model::control::fetch_ok::FetchOk;
use moqtail::model::control::request_error::RequestError;
use moqtail::model::data::fetch_header::FetchHeader;
use moqtail::model::error::RequestErrorCode;
use moqtail::model::common::tuple::{Tuple, TupleField};
use moqtail::model::control::constant::PublishDoneStatusCode;
use moqtail::model::control::control_message::ControlMessage;
use moqtail::model::control::publish::Publish;
use moqtail::model::control::publish_done::PublishDone;
use moqtail::model::control::publish_namespace::PublishNamespace;
use moqtail::model::control::request_ok::RequestOk;
use moqtail::model::control::subscribe_ok::SubscribeOk;
use moqtail::model::control::track_status::TrackStatus;
use moqtail::model::control::constant::GroupOrder;
use moqtail::model::data::datagram::Datagram;
use moqtail::model::data::object::Object;
use moqtail::model::data::subgroup_header::SubgroupHeader;
use moqtail::model::data::subgroup_object::SubgroupObject;
use moqtail::model::parameter::message_parameter::MessageParameter;
use moqtail::model::property::object_property::ObjectProperty;
use moqtail::transport::connection::{TransportConnection, TransportSendStream};
use moqtail::transport::control_stream_handler::ControlStreamHandler;
use moqtail::transport::data_stream_handler::{HeaderInfo, SendDataStream};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;
use tracing::{debug, error, info, warn};

// [YC] add
use std::path::Path; // 記得在上方引入這個
use std::fs;
// [YC] add

pub struct PublishConfig {
    pub namespace: String,
    pub track_name: String,
    pub delivery_mode: DeliveryMode,
    pub group_count: u64,
    pub interval: u64,
    pub objects_per_group: u64,
    pub object_id_step: u64,
    pub group_id_step: u64,
    pub payload_size: usize,
    pub track_alias: u64,
    pub publisher_priority: u8,
}

pub struct PublishNamespaceConfig {
    pub namespace: String,
    /// PUBLISH every track of the dataset's catalog at start (`publish_tracks`); `READY` goes into `log_dir`
    pub publish_tracks: bool,
    pub log_dir: String,
    pub send_policy: crate::cli::SendPolicyKind,
    pub delivery_mode: DeliveryMode,
    pub group_count: u64,
    pub interval: u64,
    pub objects_per_group: u64,
    pub object_id_step: u64,
    pub group_id_step: u64,
    pub payload_size: usize,
    pub publisher_priority: u8,
}

// [YC] Main run
pub async fn run_namespace(moq: MoqConnection, config: PublishNamespaceConfig) -> Result<()> {
    info!("[YC] Start from here: run_namespace() in publisher.rs");
  
    // 定義你的資料集根目錄，方便統一管理
    // let dataset_dir = "/home/syjintw/Desktop/streaming/gs_reader/dataset/fake_tiling_mesh_scene"; // Mesh 3DGS dataset
    // let dataset_dir = "/home/syjintw/Desktop/streaming/gs_reader/dataset/fake_tiling_3dgs_scene"; // Original 3DGS dataset
    // let dataset_dir = "/home/syjintw/Desktop/streaming/gs_reader/dataset/fake_tiling_lapisgs_scene"; // LapisGS dataset
    // let dataset_dir = "/home/syjintw/Desktop/streaming/gs_reader/dataset/fake_tiling_lmg_scene"; // LMG dataset

    // let dataset_dir = "/home/syjintw/Desktop/streaming/gs_reader/dataset/fake_tiling_3dgs_scene_gzip"; // Original 3DGS dataset - gzip
    // let dataset_dir = "/home/syjintw/Desktop/streaming/gs_reader/dataset/fake_tiling_3dgs_scene_draco"; // Original 3DGS dataset - draco

    // let dataset_dir = "/home/syjintw/Desktop/streaming/gs_reader/dataset/tiling_lmg_ship_hover_80k"; // Real LMG dataset
    let dataset_dir = &*Box::leak(std::env::var("MOQ_DATASET_DIR").unwrap_or("/home/syjintw/Desktop/streaming/gs_reader/dataset/tiling_lmg_ship_hover_80k_gzip".into()).into_boxed_str()); // Real LMG dataset - gzip

    // Keep `moq` alive for the session; the control stream carries only SETUP now.
    let connection = moq.connection.clone(); // 建立連線

    let ns = Tuple::from_utf8_path(&config.namespace);

    // Step 1: Announce namespace on its own request stream (kept open below).
    let _namespace_stream = publish_namespace(&connection, &ns).await?;

    let data_config = DataConfig {
        delivery_mode: config.delivery_mode,
        group_count: config.group_count,
        interval: config.interval,
        objects_per_group: config.objects_per_group,
        object_id_step: config.object_id_step,
        group_id_step: config.group_id_step,
        payload_size: config.payload_size,
        publisher_priority: config.publisher_priority,
    };

    // Step 2: the relay forwards each SUBSCRIBE on its own bidirectional request
    // stream. Accept those streams and answer SUBSCRIBE on the same stream.
    let track_alias_counter = Arc::new(std::sync::atomic::AtomicU64::new(1));
    let send_policy: Arc<dyn SendPolicy> = Arc::from(send_policy::from_kind(config.send_policy, config.publisher_priority));
    let send_gate = send_policy::SendGate::new(4); // 4 track sends at once: of requested tracks when a policy sets priorities, of pushed tracks (--publish-tracks) always

    // the relay may FETCH while the tracks are pushed, so the push runs beside the request loop below
    let mut publishing = config.publish_tracks.then(|| tokio::spawn(publish_tracks(connection.clone(), ns.clone(), dataset_dir, config.log_dir.clone(), track_alias_counter.clone(), send_policy.clone(), send_gate.clone())));
    let mut _published = vec![]; // the PUBLISH request streams, open as long as the publisher runs

    info!(
        "Waiting for Subscribe request streams on namespace '{}'...",
        config.namespace
    );

    loop {
        let accepted = tokio::select! {
            streams = connection.accept_bi() => streams,
            Some(done) = async { match &mut publishing { Some(p) => Some(p.await), None => None } } => {
                _published = done??; // a track that could not be published stops the publisher with the error
                publishing = None;
                continue;
            }
        };
        let (send, recv) = match accepted {
        Ok(streams) => streams,
        Err(e) => {
            warn!("Request stream accept ended: {:?}", e); // the publisher stops here: the reason belongs in its log
            break;
        }
        };

        let conn = connection.clone();
        let dc = data_config.clone();
        let counter = track_alias_counter.clone();
        let send_policy = send_policy.clone();
        let send_gate = send_gate.clone();

        tokio::spawn(async move {
        let mut request_stream = ControlStreamHandler::new(send, recv);
        
        match request_stream.next_message().await {
            Ok(ControlMessage::Subscribe(m)) => {
            let track_alias = counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            
            // 將 Client 要求的 Track 轉成字串，方便我們判斷
            let req_track_name = m.track_name.to_string();

            info!(
                "Received Subscribe on request stream: request_id={}, track={:?}, assigning track_alias={}",
                m.request_id, m.track_name, track_alias
            );

            let ok = SubscribeOk::new(track_alias, vec![], vec![]);
            if let Err(e) = request_stream.send_impl(&ok).await {
                error!("Failed to send SubscribeOk: {:?}", e);
                return;
            }
            
            let sub_prio = m.subscribe_parameters.iter().find_map(|p| match p {
                MessageParameter::SubscriberPriority { priority } => Some(*priority),
                _ => None,
            });
            let plan = send_policy.plan(&req_track_name, sub_prio);

            // 根據 track 名稱，決定要送什麼檔案給 Client
            tokio::select! {
                res = async {
                    if req_track_name == "metadata" {
                        info!("[Publisher] 正在發送 metadata.json");
                        
                        // 讀取本地真實檔案
                        let meta_path = format!("{}/scene_manifest.json", dataset_dir);
                        let payload = fs::read(&meta_path)
                        .unwrap_or_else(|_| panic!("找不到 {} 檔案！請檢查路徑", meta_path));
                        
                        drop(send_group(&conn, track_alias, 0, &plan, &[payload.as_slice()]).await?); // 主動關閉資料流，讓 Client 瞬間收到 None

                        info!("[Publisher] scene_manifest.json 發送完畢");
                        
                        std::future::pending::<()>().await;

                    } else if req_track_name.starts_with("tile_") {
                        info!("[Publisher] 收到點雲請求，準備發送: {}.ply", req_track_name);
                        drop(send_tile(&conn, dataset_dir, &req_track_name, track_alias, &plan, &send_gate).await?.0); // 主動關閉資料流，讓 Client 瞬間收到 None
                        info!("[Publisher] {} 發送完畢，保持軌道開啟等待 Client 斷開...", req_track_name);
                        std::future::pending::<()>().await;

                    } else {
                        // 如果不是我們要的檔案，就執行 Moqtail 原本的送假資料測試程式
                        send_data(&conn, track_alias, &dc).await?;
                    }
                    
                    // 告訴 Rust 執行成功
                    Ok::<(), anyhow::Error>(())
                } => {
                match res {
                    Ok(()) => {
                    send_publish_done(&mut request_stream, m.request_id, stream_count(&dc)).await;
                    }
                    Err(e) => error!("Data sending failed: {:?}", e),
                }
                }
                _ = request_stream.next_message() => {
                info!("Subscriber cancelled (stream reset); stopping data delivery");
                }
            }
            drop(request_stream);
            }
            Ok(ControlMessage::Fetch(m)) => {
            // relay cache miss (expired or evicted): the relay asks us for the range instead of its cache
            if let Err(e) = serve_fetch(&conn, &mut request_stream, &m, dataset_dir).await {
                error!("FETCH request_id={} failed: {:?}", m.request_id, e);
            }
            }
            Ok(ControlMessage::TrackStatus(m)) => {
            let ok = RequestOk::new(vec![]);
            let _ = request_stream.send_impl(&ok).await;
            }
            Ok(ControlMessage::Publish(m)) => {
            let ok = RequestOk::new(vec![]);
            let _ = request_stream.send_impl(&ok).await;
            }
            Ok(other) => info!("Unexpected message on request stream: {:?}", other),
            Err(e) => info!("Request stream read error: {:?}", e),
        }
        });
    }

    info!("Waiting before closing connection...");
    tokio::time::sleep(tokio::time::Duration::from_secs(2)).await;
    info!("Closing connection...");
    connection.close(0u32, b"Done");
    Ok(())
}

/// One group of a track on one subgroup stream: the header, then the group's objects in id order. A track of several
/// groups is one call per group. The stream comes back flushed and open: dropping it closes it.
async fn send_group(
  conn: &Arc<TransportConnection>,
  track_alias: u64,
  group_id: u64,
  plan: &send_policy::SendPlan,
  objects: &[&[u8]],
) -> Result<Arc<Mutex<TransportSendStream>>> {
  let stream = conn.open_uni().await?;
  if let Some(sp) = plan.stream_priority {
    stream.set_priority(sp);
  }
  let stream = Arc::new(Mutex::new(stream));
  let header = SubgroupHeader::new_with_explicit_id(track_alias, group_id, 1u64, Some(plan.publisher_priority), true, true, true); // last flag: first_object
  let mut handler = SendDataStream::new(stream.clone(), HeaderInfo::Subgroup { header }).await?;
  for (id, data) in objects.iter().enumerate() {
    let id = id as u64;
    let object = SubgroupObject { object_id: id, properties: Some(vec![]), object_status: None, payload: Some(Bytes::copy_from_slice(data)) };
    // delta-coded against the previous id
    handler.send_object(&Object::try_from_subgroup(object, track_alias, group_id, Some(1), Some(plan.publisher_priority))?, id.checked_sub(1)).await?;
  }
  handler.flush().await?;
  Ok(stream)
}

/// A static tile's track (`tile_x_y_z_L`): its file sent as group 0, the one group a static tile has. Returns the
/// stream as `send_group` leaves it and the number of objects sent.
async fn send_tile(
  conn: &Arc<TransportConnection>,
  dataset_dir: &'static str,
  name: &str,
  track_alias: u64,
  plan: &send_policy::SendPlan,
  gate: &Arc<send_policy::SendGate>,
) -> Result<(Arc<Mutex<TransportSendStream>>, u64)> {
  let idx: Vec<i32> = name.split('_').skip(1).map(str::parse).collect::<Result<_, _>>().unwrap_or_default();
  anyhow::ensure!(idx.len() == 4, "track name {name}: want tile_x_y_z_layer");
  let folder = format!("tile_{}_{}_{}", idx[0], idx[1], idx[2]);
  let _slot = match plan.stream_priority {
    Some(sp) => Some(gate.acquire(sp).await),
    None => None,
  };
  // file read off the async threads: with every tile requested at once, blocking reads stalled all
  // of them, keep-alives stopped and the relay dropped the connection after the 7 s idle
  // timeout (2026-11-03 large-scene pilot: "Upstream subscription failed")
  let track = name.to_string();
  let payload = tokio::task::spawn_blocking(move || read_track(dataset_dir, &folder, &track))
    .await?
    .ok_or_else(|| anyhow::anyhow!("no file of track {name} in {dataset_dir}"))?;
  // the payload ends with this call: the relay holds the track then, and a task that kept it while parked kept every
  // track in memory (Exp. 1 smoke 2026-11-10)
  let objects = object_chunks(&payload);
  Ok((send_group(conn, track_alias, 0, plan, &objects).await?, objects.len() as u64))
}

/// The catalog's `track_names`, the tracks a client-ranked viewer may ask for.
fn track_names(catalog: &[u8]) -> Result<Vec<String>> {
  let catalog: serde_json::Value = serde_json::from_slice(catalog)?;
  Ok(serde_json::from_value(catalog["track_names"].clone())?)
}

/// The largest object the relay holds of a track (TRACK_STATUS, draft-18 §10.14); None while it holds none.
async fn relay_largest(conn: &Arc<TransportConnection>, request_id: u64, namespace: &Tuple, name: &str) -> Result<Option<Location>> {
  let ask = TrackStatus::new_latest_object(request_id, namespace.clone(), TupleField::from_utf8(name), 128, GroupOrder::Ascending, true, vec![]);
  let (_, ok) = ControlStreamHandler::request(conn, ControlMessage::TrackStatus(Box::new(ask))).await.map_err(|e| anyhow::anyhow!("TRACK_STATUS {name}: {e}"))?;
  Ok(ok.parameters.into_iter().find_map(|p| match p {
    MessageParameter::LargestObject { location } => Some(location),
    _ => None,
  }))
}

/// How long the relay may take to cache a track's end after its QUIC acknowledged it, before the publisher gives up: a
/// track the relay never takes in must fail the start-up, not hang it. Not tuned; the longest wait seen is in READY.
const CACHE_WAIT: Duration = Duration::from_secs(60);
/// The relay allows this many request streams (`--max-request-streams`), and each PUBLISH keeps one for the publisher's life.
const RELAY_REQUEST_STREAMS: usize = 10_000;

/// PUBLISH (draft-18 §9.5, way 1) of every track the dataset's catalog names, so the relay holds the scene before a
/// viewer asks (§9.1): each on its own request stream with Forward State 1, its objects sent at once, the request left
/// open (the relay drops a track and its cache when its last publisher is done). `<log_dir>/READY` is written and the
/// request streams are returned once the relay itself reports every track's last object: its acknowledgement of the
/// bytes says only that its QUIC has them, not that its cache does.
async fn publish_tracks(
  conn: Arc<TransportConnection>,
  namespace: Tuple,
  dataset_dir: &'static str,
  log_dir: String,
  aliases: Arc<std::sync::atomic::AtomicU64>,
  send_policy: Arc<dyn SendPolicy>,
  gate: Arc<send_policy::SendGate>,
) -> Result<Vec<ControlStreamHandler>> {
  use std::sync::atomic::{AtomicU64, Ordering};
  let catalog = tokio::task::spawn_blocking(move || fs::read(format!("{dataset_dir}/catalog.json"))).await?;
  let catalog = catalog.map_err(|e| anyhow::anyhow!("--publish-tracks needs {dataset_dir}/catalog.json: {e}"))?;
  // request ids are unique per session and a client's are even: 0 is the PUBLISH_NAMESPACE
  let request_ids = Arc::new(AtomicU64::new(2));
  let mut tasks = tokio::task::JoinSet::new();
  let names = track_names(&catalog)?;
  // past the limit open_bi would wait for ever, without a word; 1 000 left for the namespace, TRACK_STATUS and the relay's own requests
  anyhow::ensure!(names.len() + 1_000 <= RELAY_REQUEST_STREAMS, "{} tracks need more request streams than the relay allows ({RELAY_REQUEST_STREAMS})", names.len());
  for name in names {
    let (conn, namespace, aliases, send_policy, gate, request_ids) =
      (conn.clone(), namespace.clone(), aliases.clone(), send_policy.clone(), gate.clone(), request_ids.clone());
    tasks.spawn(async move {
      let alias = aliases.fetch_add(1, Ordering::Relaxed);
      let publish = Publish::new(request_ids.fetch_add(2, Ordering::Relaxed), namespace.clone(), TupleField::from_utf8(&name), alias, vec![MessageParameter::Forward { forward: true }], vec![]);
      let (request, ok) = ControlStreamHandler::request(&conn, ControlMessage::Publish(Box::new(publish))).await.map_err(|e| anyhow::anyhow!("PUBLISH {name}: {e}"))?;
      // The whole track goes out, so the answer must ask for all of it: Forward State 1 (0 would mean: nothing until a
      // subscriber exists, §9.5) and a filter that starts at {0, 0}. A filter relative to the largest object does: nothing
      // of the track was published before this PUBLISH (§5.1.2).
      let wants_all = |p: &MessageParameter| match p {
        MessageParameter::Forward { forward } => *forward,
        MessageParameter::SubscriptionFilter { start_location, end_group, .. } => {
          end_group.is_none() && start_location.as_ref().is_none_or(|s| *s == Location::new(0, 0))
        }
        _ => true,
      };
      anyhow::ensure!(ok.parameters.iter().all(wants_all), "PUBLISH {name}: want REQUEST_OK for the whole track with Forward State 1, got {ok:?}");
      // A push has no requester to wait for, so it always takes a slot of the send gate, also under a policy that sets
      // no priorities (send_tile takes none then): 3,390 tracks read and sent at once held the machine at load 100.
      let plan = send_policy.plan(&name, None);
      let (stream, objects) = {
        let _slot = if plan.stream_priority.is_none() { Some(gate.acquire(0).await) } else { None };
        send_tile(&conn, dataset_dir, &name, alias, &plan, &gate).await?
      };
      anyhow::ensure!(objects > 0, "track {name} has no objects");
      stream.lock().await.finish_acked().await.map_err(|e| anyhow::anyhow!("track {name}: {e:?}"))?;
      let (acked, last) = (std::time::Instant::now(), Some(Location::new(0, objects - 1)));
      loop {
        let largest = relay_largest(&conn, request_ids.fetch_add(2, Ordering::Relaxed), &namespace, &name).await?;
        if largest == last {
          return Ok((request, acked.elapsed()));
        }
        anyhow::ensure!(acked.elapsed() < CACHE_WAIT, "track {name}: the relay holds up to {largest:?} of {last:?}, {CACHE_WAIT:?} after it acknowledged all of it");
        tokio::time::sleep(Duration::from_millis(50)).await; // its reader has not cached the track's end yet
      }
    });
  }
  let (mut open, mut slowest) = (Vec::with_capacity(tasks.len()), Duration::ZERO);
  while let Some(done) = tasks.join_next().await {
    let (request, waited): (ControlStreamHandler, Duration) = done??;
    open.push(request);
    slowest = slowest.max(waited);
  }
  let ready = format!("{} tracks in the relay's cache; the slowest {:.3} s after its acknowledgement\n", open.len(), slowest.as_secs_f64());
  tokio::task::spawn_blocking(move || std::fs::create_dir_all(&log_dir).and_then(|_| std::fs::write(format!("{log_dir}/READY"), ready))).await??;
  Ok(open)
}

pub async fn run(moq: MoqConnection, config: PublishConfig) -> Result<()> {
  info!("[YC] Start from here: run() in publisher.rs");
  // Keep `moq` alive for the whole function: its control stream carries only
  // SETUP now, but must stay open for the session's lifetime. The PUBLISH request
  // uses its own bidi stream; objects go out on uni streams.
  let connection = moq.connection.clone();

  let ns = Tuple::from_utf8_path(&config.namespace);

  let data_config = DataConfig {
    delivery_mode: config.delivery_mode,
    group_count: config.group_count,
    interval: config.interval,
    objects_per_group: config.objects_per_group,
    object_id_step: config.object_id_step,
    group_id_step: config.group_id_step,
    payload_size: config.payload_size,
    publisher_priority: config.publisher_priority,
  };

  publish_track(
    &connection,
    &ns,
    &config.track_name,
    config.track_alias,
    &data_config,
  )
  .await?;

  // Keep connection alive briefly to ensure delivery
  info!("Waiting before closing connection...");
  tokio::time::sleep(Duration::from_secs(2)).await;

  info!("Closing connection...");
  connection.close(0u32, b"Done");

  Ok(())
}

/// Announce a namespace on its own bidi request stream. Returns the stream, which
/// the caller keeps open for the announcement's lifetime.
async fn publish_namespace(
  connection: &Arc<TransportConnection>,
  namespace: &Tuple,
) -> Result<ControlStreamHandler> {
  info!("Publishing namespace...");
  let publish_namespace = PublishNamespace::new(0, namespace.clone(), &[]);

  // The response returns on this same request stream, so it needs no request id.
  let (request_stream, _) = ControlStreamHandler::request(connection, ControlMessage::PublishNamespace(Box::new(publish_namespace)))
    .await
    .map_err(|e| anyhow::anyhow!("PUBLISH_NAMESPACE: {e}"))?;
  info!("Namespace published successfully");
  Ok(request_stream)
}

#[derive(Clone)]
struct DataConfig {
  delivery_mode: DeliveryMode,
  group_count: u64,
  interval: u64,
  objects_per_group: u64,
  object_id_step: u64,
  group_id_step: u64,
  payload_size: usize,
  publisher_priority: u8,
}

/// Send PUBLISH_DONE as the final message on a subscription's request stream to
/// signal the publisher is done sending objects for it.
async fn send_publish_done(
  request_stream: &mut ControlStreamHandler,
  request_id: u64,
  stream_count: u64,
) {
  let reason = ReasonPhrase::try_new("done".to_string()).expect("reason within length limit");
  let done = PublishDone::new(
    request_id,
    PublishDoneStatusCode::TrackEnded,
    stream_count,
    reason,
  );
  if let Err(e) = request_stream
    .send(&ControlMessage::PublishDone(Box::new(done)))
    .await
  {
    error!("Failed to send PUBLISH_DONE: {:?}", e);
  } else {
    info!("Sent PUBLISH_DONE for request_id={}", request_id);
  }
}

/// Answer a standalone FETCH from the dataset files. A track's file is group 0, cut into the same 1 MB objects a
/// SUBSCRIBE delivers (`metadata` is one object), so a relay refilling an expired cache gets identical objects.
/// Range per FETCH: start inclusive; end = last object + 1, or object 0 = the whole group.
async fn serve_fetch(
  conn: &Arc<TransportConnection>,
  request_stream: &mut ControlStreamHandler,
  m: &Fetch,
  dataset_dir: &str,
) -> Result<()> {
  let reject = |code: RequestErrorCode, why: &str| {
    ControlMessage::RequestError(Box::new(RequestError::new(code, 0, ReasonPhrase::try_new(why.to_string()).unwrap())))
  };
  let Some(props) = &m.standalone_fetch_props else {
    return request_stream.send(&reject(RequestErrorCode::NotSupported, "only standalone FETCH")).await.map_err(|e| anyhow::anyhow!("{:?}", e));
  };
  let name = props.track_name.to_string();
  let (path, chunk) = if name == "metadata" {
    (Some(std::path::PathBuf::from(format!("{}/scene_manifest.json", dataset_dir))), usize::MAX)
  } else {
    let folder = name.rsplit_once('_').map(|(f, _)| f).unwrap_or(&name);
    (None, 1024 * 1024)
  };
  let payload = match path {
    Some(p) => fs::read(p).ok(),
    None => name.rsplit_once('_').and_then(|(folder, _)| read_track(dataset_dir, folder, &name)),
  };
  let Some(payload) = payload else {
    return request_stream.send(&reject(RequestErrorCode::DoesNotExist, "no such track")).await.map_err(|e| anyhow::anyhow!("{:?}", e));
  };
  let chunks: Vec<&[u8]> = if chunk == usize::MAX { payload.chunks(chunk).collect() } else { object_chunks(&payload) };
  let n = chunks.len() as u64;
  let (s, e) = (&props.start_location, &props.end_location);
  let first = if s.group == 0 { s.object } else { n }; // only group 0 exists
  let last = if e.group > 0 || e.object == 0 { n } else { e.object.min(n) };
  // INVALID_RANGE when Start is past the largest object (draft-18 §10.12.3), and for an End before Start, which a relay
  // closes the session for. A range inside the track that holds no object (End = Start) is a FETCH_OK and an empty stream.
  if first >= n || last < first {
    return request_stream.send(&reject(RequestErrorCode::InvalidRange, "range outside the track")).await.map_err(|e| anyhow::anyhow!("{:?}", e));
  }
  let ok = FetchOk::new(last == n, Location::new(0, last), vec![], vec![]);
  request_stream.send(&ControlMessage::FetchOk(Box::new(ok))).await.map_err(|e| anyhow::anyhow!("{:?}", e))?;

  let stream = conn.open_uni().await?;
  let header_info = HeaderInfo::Fetch { header: FetchHeader::new(m.request_id), fetch_request: m.clone() };
  let mut handler = SendDataStream::new(Arc::new(tokio::sync::Mutex::new(stream)), header_info).await?;
  for id in first..last {
    let obj = SubgroupObject {
      object_id: id,
      properties: Some(vec![]),
      object_status: None,
      payload: Some(Bytes::copy_from_slice(chunks[id as usize])),
    };
    // subgroup 1 and publisher priority 1, as the SUBSCRIBE path's subgroup header
    handler.send_object(&Object::try_from_subgroup(obj, 0, 0, Some(1), Some(1))?, None).await?;
  }
  handler.flush().await?;
  handler.finish().await?;
  info!("[Publisher] FETCH {} objects {}..{} sent (request_id={})", name, first, last, m.request_id);
  Ok(())
}

async fn publish_track(
  connection: &Arc<TransportConnection>,
  namespace: &Tuple,
  track_name: &str,
  track_alias: u64,
  data_config: &DataConfig,
) -> Result<()> {
  info!("Publishing track: track_alias={}", track_alias);
  let publish = Publish::new(
    0, // request_id
    namespace.clone(),
    TupleField::from_utf8(track_name),
    track_alias,
    vec![MessageParameter::Forward { forward: true }],
    vec![],
  );

  // PUBLISH opens its own bidi request stream; the response returns on it.
  let (mut request_stream, ok) = ControlStreamHandler::request(connection, ControlMessage::Publish(Box::new(publish)))
    .await
    .map_err(|e| anyhow::anyhow!("PUBLISH: {e}"))?;
  // PUBLISH is answered by REQUEST_OK (PUBLISH_OK); Track Properties must be empty.
  ok.validate_track_properties(false).map_err(|_| anyhow::anyhow!("PUBLISH_OK carried Track Properties"))?;
  info!("Track published");

  // Hold the request stream open while objects are delivered on uni streams.
  let result = send_data(connection, track_alias, data_config).await;

  // PUBLISH_DONE is the final message on the request stream once all objects are
  // delivered, so the peer learns the publisher is done rather than inferring it
  // from the stream closing.
  if result.is_ok() {
    send_publish_done(&mut request_stream, 0, stream_count(data_config)).await;
  }

  drop(request_stream);
  result
}

/// Number of subgroup streams a run opens (one per group); datagram mode opens none.
fn stream_count(config: &DataConfig) -> u64 {
  match config.delivery_mode {
    DeliveryMode::Subgroup => config.group_count,
    DeliveryMode::Datagram => 0,
  }
}

async fn send_data(
  connection: &Arc<TransportConnection>,
  track_alias: u64,
  config: &DataConfig,
) -> Result<()> {
  match config.delivery_mode {
    DeliveryMode::Datagram => {
      send_datagrams(
        connection,
        track_alias,
        config.group_count,
        config.interval,
        config.objects_per_group,
        config.object_id_step,
        config.group_id_step,
        config.payload_size,
        config.publisher_priority,
      )
      .await
    }
    DeliveryMode::Subgroup => {
      send_via_streams(
        connection,
        track_alias,
        config.group_count,
        config.interval,
        config.objects_per_group,
        config.object_id_step,
        config.group_id_step,
        config.payload_size,
        config.publisher_priority,
      )
      .await
    }
  }
}

#[allow(clippy::too_many_arguments)]
async fn send_datagrams(
  connection: &TransportConnection,
  track_alias: u64,
  group_count: u64,
  interval_ms: u64,
  objects_per_group: u64,
  object_id_step: u64,
  group_id_step: u64,
  payload_size: usize,
  publisher_priority: u8,
) -> Result<()> {
  let interval = Duration::from_millis(interval_ms);
  info!(
    "Sending datagrams: {} groups, {} objects/group, object-id step {}, group-id step {}, {} byte payloads",
    group_count, objects_per_group, object_id_step, group_id_step, payload_size
  );

  for g in 0..group_count {
    let group_id = g * group_id_step;
    for i in 0..objects_per_group {
      let object_id = i * object_id_step;
      let payload = generate_payload(payload_size);

      // Communicate the ID gaps explicitly.
      let mut properties = Vec::new();
      if g > 0 && i == 0 && group_id_step > 1 {
        properties.push(ObjectProperty::PriorGroupIdGap {
          gap: group_id_step - 1,
        });
      }
      if i > 0 && object_id_step > 1 {
        properties.push(ObjectProperty::PriorObjectIdGap {
          gap: object_id_step - 1,
        });
      }

      let datagram_obj = Datagram::new_payload(
        track_alias,
        group_id,
        object_id,
        Some(publisher_priority),
        Some(properties),
        Bytes::from(payload),
        false, // end_of_group
      );

      let serialized = datagram_obj.serialize()?;

      match connection.send_datagram(serialized) {
        Ok(_) => {
          let total = g * objects_per_group + i;
          if should_log(total) {
            info!(
              "Sent datagram: group={}, object={}, size={} bytes",
              group_id, object_id, payload_size
            );
          } else {
            debug!("Sent datagram: group={}, object={}", group_id, object_id);
          }
        }
        Err(e) => {
          error!(
            "Failed to send datagram: group={}, object={}, error={:?}",
            group_id, object_id, e
          );
        }
      }

      tokio::time::sleep(interval).await;
    }
  }

  info!("All datagrams sent");
  Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn send_via_streams(
  connection: &TransportConnection,
  track_alias: u64,
  group_count: u64,
  interval_ms: u64,
  objects_per_group: u64,
  object_id_step: u64,
  group_id_step: u64,
  payload_size: usize,
  publisher_priority: u8,
) -> Result<()> {
  let interval = Duration::from_millis(interval_ms);
  info!(
    "Sending via streams: {} groups, {} objects/group, object-id step {}, group-id step {}, {} byte payloads",
    group_count, objects_per_group, object_id_step, group_id_step, payload_size
  );

  for g in 0..group_count {
    let group_id = g * group_id_step;
    info!("Opening stream for group {}", group_id);
    let stream = connection.open_uni().await?;

    let sub_header = SubgroupHeader::new_with_explicit_id(
      track_alias,
      group_id,
      1u64,
      Some(publisher_priority),
      true,
      true,
      true, // first_object: a fresh stream is opened per group, so its first object is
            // the first the publisher produced in this subgroup
    );
    let header_info = HeaderInfo::Subgroup { header: sub_header };
    let stream = Arc::new(Mutex::new(stream));
    let mut handler = SendDataStream::new(stream, header_info).await?;

    let mut prev_object_id = None;
    for i in 0..objects_per_group {
      let object_id = i * object_id_step;
      let payload = generate_payload(payload_size);

      // Communicate the ID gaps explicitly: the first object
      // of a skipped group carries Prior Group ID Gap; every skipped object
      // carries Prior Object ID Gap.
      let mut properties = Vec::new();
      if g > 0 && i == 0 && group_id_step > 1 {
        properties.push(ObjectProperty::PriorGroupIdGap {
          gap: group_id_step - 1,
        });
      }
      if i > 0 && object_id_step > 1 {
        properties.push(ObjectProperty::PriorObjectIdGap {
          gap: object_id_step - 1,
        });
      }

      let subgroup_obj = SubgroupObject {
        object_id,
        properties: Some(properties),
        object_status: None,
        payload: Some(Bytes::from(payload)),
      };
      let object =
        Object::try_from_subgroup(subgroup_obj, track_alias, group_id, Some(group_id), Some(1))?;

      match handler.send_object(&object, prev_object_id).await {
        Ok(_) => {
          let total = g * objects_per_group + i;
          if should_log(total) {
            info!(
              "Sent object: group={}, object={}, size={} bytes",
              group_id, object_id, payload_size
            );
          } else {
            debug!("Sent object: group={}, object={}", group_id, object_id);
          }
        }
        Err(e) => {
          error!(
            "Failed to send object: group={}, object={}, error={:?}",
            group_id, object_id, e
          );
        }
      }
      prev_object_id = Some(object_id);
      tokio::time::sleep(interval).await;
    }

    handler.flush().await?;
    info!("Stream flushed for group {}", group_id);
  }

  info!("All streams sent");
  Ok(())
}

fn generate_payload(size: usize) -> Vec<u8> {
  // Simple PRNG for reproducible test payloads
  let mut seed: u64 = 0x123456789abcdef0;
  (0..size)
    .map(|_| {
      seed ^= seed << 13;
      seed ^= seed >> 7;
      seed ^= seed << 17;
      (seed & 0xFF) as u8
    })
    .collect()
}

/// Objects of one track file. Default: 1 MB slices (the testbed's unchanged behaviour). With MOQ_OBJECT_ROWS=n and a
/// PLY payload: object 0 = header + n rows, then n rows per object, so every object holds whole Gaussians and is usable
/// on its own (same unit as the edge's batches of n Gaussians).
fn object_chunks(payload: &[u8]) -> Vec<&[u8]> {
  if let Some(blobs) = spz_objects(payload) {
    return blobs;
  }
  const END: &[u8] = b"end_header\n";
  let rows = std::env::var("MOQ_OBJECT_ROWS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
  let ply = || {
    let h = payload.windows(END.len()).position(|w| w == END)? + END.len();
    let head = std::str::from_utf8(&payload[..h]).ok()?;
    let n: usize = head.lines().find_map(|l| l.strip_prefix("element vertex "))?.trim().parse().ok()?;
    (n > 0 && (payload.len() - h) % n == 0).then(|| (h, (payload.len() - h) / n))
  };
  match (rows > 0).then(ply).flatten() {
    Some((h, row)) => {
      let mut out = vec![&payload[..(h + rows * row).min(payload.len())]];
      out.extend(payload[out[0].len()..].chunks(rows * row));
      out
    }
    None => payload.chunks(1024 * 1024).collect(),
  }
}

/// A track coded with SPZ (data/spz_encode_dataset.py): magic `SPZO`, u32 object count n, n x u32 blob size, then the
/// blobs. Each blob is one MoQ object (1024 Gaussians coded together, decodable alone).
fn spz_objects(payload: &[u8]) -> Option<Vec<&[u8]>> {
  if payload.len() < 8 || &payload[..4] != b"SPZO" {
    return None;
  }
  let n = u32::from_le_bytes(payload[4..8].try_into().ok()?) as usize;
  let mut at = 8 + 4 * n;
  let mut out = Vec::with_capacity(n);
  for i in 0..n {
    let s = u32::from_le_bytes(payload.get(8 + 4 * i..12 + 4 * i)?.try_into().ok()?) as usize;
    out.push(payload.get(at..at + s)?);
    at += s;
  }
  (at == payload.len()).then_some(out)
}

/// Bytes of track `name` (`tile_x_y_z_L`) in `<dataset>/<folder>/`: the file `<name>.*` if there is one, else the tile
/// stored once (`<folder>.ply`) with its rows permuted by `order_<L>.u32` (one u32 row position per Gaussian, best first:
/// one sorted index list per viewing direction instead of one copy per direction).
pub(crate) fn read_track(dataset_dir: &str, folder: &str, name: &str) -> Option<Vec<u8>> {
  let pattern = format!("{}/{}/{}.*", dataset_dir, folder, name);
  if let Some(p) = glob::glob(&pattern).ok().and_then(|mut g| g.find_map(Result::ok)) {
    return fs::read(p).ok();
  }
  let layer = name.rsplit_once('_')?.1;
  let order = fs::read(format!("{}/{}/order_{}.u32", dataset_dir, folder, layer)).ok()?;
  let base = fs::read(format!("{}/{}/{}.ply", dataset_dir, folder, folder)).ok()?;
  const END: &[u8] = b"end_header\n";
  let h = base.windows(END.len()).position(|w| w == END)? + END.len();
  let n = order.len() / 4;
  let row = (base.len() - h) / n;
  let mut out = Vec::with_capacity(base.len());
  out.extend_from_slice(&base[..h]);
  for i in order.chunks_exact(4) {
    let r = u32::from_le_bytes([i[0], i[1], i[2], i[3]]) as usize;
    out.extend_from_slice(&base[h + r * row..h + (r + 1) * row]);
  }
  Some(out)
}

#[cfg(test)]
mod publish_tests {
  /// The tracks the publisher PUBLISHes are the catalog's `track_names`, in its order; a catalog without the list is an error.
  #[test]
  fn the_published_tracks_are_the_catalogs() {
    let names = super::track_names(br#"{"scene":"s","track_names":["tile_0_0_0_0","tile_0_0_0_1"]}"#).unwrap();
    assert_eq!(names, ["tile_0_0_0_0", "tile_0_0_0_1"]);
    assert!(super::track_names(br#"{"scene":"s"}"#).is_err());
  }
}

#[cfg(test)]
mod read_track_tests {
  use super::read_track;

  #[test]
  fn permutes_rows_by_order_list() {
    let d = std::env::temp_dir().join(format!("read_track_{}", std::process::id()));
    std::fs::create_dir_all(d.join("tile_3_0_0")).unwrap();
    let mut base = b"ply\nelement vertex 3\nend_header\n".to_vec();
    base.extend_from_slice(b"AAAABBBBCCCC"); // 3 rows of 4 B
    std::fs::write(d.join("tile_3_0_0/tile_3_0_0.ply"), &base).unwrap();
    let order: Vec<u8> = [2u32, 0, 1].iter().flat_map(|i| i.to_le_bytes()).collect();
    std::fs::write(d.join("tile_3_0_0/order_5.u32"), order).unwrap();
    let out = read_track(d.to_str().unwrap(), "tile_3_0_0", "tile_3_0_0_5").unwrap();
    assert_eq!(&out[out.len() - 12..], b"CCCCAAAABBBB");
    assert_eq!(&out[..out.len() - 12], b"ply\nelement vertex 3\nend_header\n");
    assert!(read_track(d.to_str().unwrap(), "tile_3_0_0", "tile_3_0_0_6").is_none());
    std::fs::remove_dir_all(d).ok();
  }
}

#[cfg(test)]
mod spz_objects_tests {
  use super::{object_chunks, spz_objects};

  #[test]
  fn splits_spzo_into_blobs_and_rejects_bad_sizes() {
    let mut f = b"SPZO".to_vec();
    f.extend_from_slice(&2u32.to_le_bytes());
    f.extend_from_slice(&3u32.to_le_bytes());
    f.extend_from_slice(&2u32.to_le_bytes());
    f.extend_from_slice(b"abcde");
    assert_eq!(spz_objects(&f).unwrap(), vec![&b"abc"[..], &b"de"[..]]);
    assert_eq!(object_chunks(&f).len(), 2);
    f.push(b'x'); // trailing byte: sizes no longer add up
    assert!(spz_objects(&f).is_none());
  }
}
