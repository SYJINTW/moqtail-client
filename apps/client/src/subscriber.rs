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
use crate::stats::ReceptionStats;
use crate::utils::should_log;
use anyhow::Result;
use moqtail::model::common::tuple::{Tuple, TupleField};
use moqtail::model::control::constant::{FetchType, GroupOrder};
use moqtail::model::control::control_message::ControlMessage;
use moqtail::model::control::fetch::Fetch;
use moqtail::model::control::request_ok::RequestOk;
use moqtail::model::control::request_update::RequestUpdate;
use moqtail::model::control::subscribe::Subscribe;
use moqtail::model::control::subscribe_tracks::SubscribeTracks;
use moqtail::model::data::datagram::Datagram;
use moqtail::model::parameter::message_parameter::MessageParameter;
use moqtail::transport::connection::TransportConnection;
use moqtail::transport::control_stream_handler::ControlStreamHandler;
use moqtail::transport::data_stream_handler::RecvDataStream;
use std::collections::BTreeMap;
use std::sync::Arc;
use tokio::sync::RwLock;
use tracing::{debug, error, info};

// [YC] add
use tokio::sync::mpsc;
use std::io::Cursor;
use ply_rs::parser::Parser;
use ply_rs::ply::{Property, PropertyAccess};

/* -------------------------------------------------------------------------- */
/*                           PLY 解析與資料格式 (59 floats)                     */
/* -------------------------------------------------------------------------- */
// 定義一個自訂的資料結構，用來接收 PLY 檔案裡的一顆高斯球
#[derive(Debug)]
struct GaussianPoint {
    // 為了簡單起見，我們先讀取最核心的 14 個屬性
    x: f32, y: f32, z: f32,
    f_dc_0: f32, f_dc_1: f32, f_dc_2: f32, // 基礎顏色 (DC)
    opacity: f32,
    scale_0: f32, scale_1: f32, scale_2: f32,
    rot_0: f32, rot_1: f32, rot_2: f32, rot_3: f32,
    // 增加一個長度為 45 的 f32 陣列來儲存 f_rest_0 到 f_rest_44
    f_rest: [f32; 45],
}

impl Default for GaussianPoint {
    fn default() -> Self {
        GaussianPoint {
            x: 0.0, y: 0.0, z: 0.0,
            f_dc_0: 0.0, f_dc_1: 0.0, f_dc_2: 0.0,
            opacity: 0.0,
            scale_0: 0.0, scale_1: 0.0, scale_2: 0.0,
            rot_0: 0.0, rot_1: 0.0, rot_2: 0.0, rot_3: 0.0,
            f_rest: [0.0; 45], // 直接將 45 個元素全部初始化為 0.0
        }
    }
}

// 實作 ply-rs 的 PropertyAccess 特徵，告訴解析器如何把檔案裡的資料填進我們的 GaussianPoint
impl PropertyAccess for GaussianPoint {
    fn new() -> Self {
        GaussianPoint::default()
    }

    fn set_property(&mut self, key: String, property: Property) {
        // PLY 檔案裡的屬性通常是 f32 (在 ply-rs 裡稱為 Float)
        if let Property::Float(v) = property {
            match key.as_str() {
                "x" => self.x = v,
                "y" => self.y = v,
                "z" => self.z = v,
                "f_dc_0" => self.f_dc_0 = v,
                "f_dc_1" => self.f_dc_1 = v,
                "f_dc_2" => self.f_dc_2 = v,
                "opacity" => self.opacity = v,
                "scale_0" => self.scale_0 = v,
                "scale_1" => self.scale_1 = v,
                "scale_2" => self.scale_2 = v,
                "rot_0" => self.rot_0 = v,
                "rot_1" => self.rot_1 = v,
                "rot_2" => self.rot_2 = v,
                "rot_3" => self.rot_3 = v,
                _ => {
                    // 如果屬性名稱以 "f_rest_" 開頭
                    if key.starts_with("f_rest_") {
                        // 擷取 "_" 後面的數字部分
                        if let Some(index_str) = key.strip_prefix("f_rest_") {
                            // 將字串轉為 usize 數字
                            if let Ok(index) = index_str.parse::<usize>() {
                                // 確保索引不會超出陣列邊界 (0 ~ 44)
                                if index < 45 {
                                    self.f_rest[index] = v;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/* -------------------------------------------------------------------------- */
/*                            新增這個函式，直接吃記憶體裡的二進位資料                            */
/* -------------------------------------------------------------------------- */
fn parse_ply_from_memory(payload: &[u8]) -> Option<(Vec<f32>, usize, usize)> {
    // 🌟 魔法在這裡：Cursor 會把 Vec<u8> 包裝成一個「虛擬檔案」，讓 Parser 可以讀取
    let mut cursor = Cursor::new(payload);
    
    let p = Parser::<GaussianPoint>::new();
    // read_ply 只要是有實作 BufRead 的東西都能吃，Cursor 剛好有實作！
    let ply = p.read_ply(&mut cursor).ok()?;
    
    let floats_per_point = 59; 
    
    if let Some(vertices) = ply.payload.get("vertex") {
        let num_points = vertices.len();
        let mut flat_buffer = Vec::with_capacity(num_points * floats_per_point);
        for point in vertices {
            flat_buffer.push(point.x);
            flat_buffer.push(point.y);
            flat_buffer.push(point.z);
            flat_buffer.push(point.f_dc_0);
            flat_buffer.push(point.f_dc_1);
            flat_buffer.push(point.f_dc_2);
            for i in 0..45 {
                flat_buffer.push(point.f_rest[i]);
            }
            flat_buffer.push(point.opacity);
            flat_buffer.push(point.scale_0);
            flat_buffer.push(point.scale_1);
            flat_buffer.push(point.scale_2);
            flat_buffer.push(point.rot_0);
            flat_buffer.push(point.rot_1);
            flat_buffer.push(point.rot_2);
            flat_buffer.push(point.rot_3);
        }
        return Some((flat_buffer, num_points, floats_per_point));
    }
    None
}


/// 輔助函式：等待並接收一個特定 track_alias 的完整檔案 (Multiple Chunks)
async fn receive_single_file(
    connection: &Arc<TransportConnection>,
    expected_alias: u64,
) -> Result<Vec<u8>> {
    let pending_fetches = Arc::new(RwLock::new(BTreeMap::new()));
    
    info!("[Client] ⏳ 等待 Publisher 開啟資料通道 (期待 track_alias={})...", expected_alias);
    loop {
        let stream = connection.accept_uni().await?;
        info!("[Client] 🚪 Publisher 已開啟資料通道，準備接收資料...");
        
        let stream_handler = RecvDataStream::new(stream, pending_fetches.clone());
        let mut handler = &stream_handler; // 注意這裡必須加 mut
        
        // 用來存放把所有小塊拼起來的完整檔案
        let mut full_payload = Vec::new();
        
        loop {
            // 讀取這條流裡面的下一個 Object
            let (next_handler, object) = handler.next_object().await;
            match object {
                Some(obj) => {
                    if obj.track_alias == expected_alias {
                        let chunk = obj.payload.unwrap_or_default().to_vec();
                        full_payload.extend_from_slice(&chunk); // 將積木接上去
                        // info!("[Client] 📦 收到 Chunk，目前累積檔案大小: {} bytes", full_payload.len());
                    }
                    // 更新 handler 準備收下一個 Object
                    handler = next_handler;
                }
                None => {
                    // Object 為 None 代表 Server 發送完畢並強制 Flush() 關閉通道了
                    info!("[Client] 🏁 資料通道關閉，接收完畢！");
                    if !full_payload.is_empty() {
                        return Ok(full_payload);
                    } else {
                        // 如果這個通道是空的，就跳出內層迴圈，繼續等下一個通道
                        break;
                    }
                }
            }
        }
    }
}

// /// 輔助函式：等待並接收一個特定 track_alias 的完整檔案 (Single Object)
// async fn receive_single_file(
//     connection: &Arc<TransportConnection>,
//     expected_alias: u64,
// ) -> Result<Vec<u8>> {
//     let pending_fetches = Arc::new(RwLock::new(BTreeMap::new()));
    
//     info!("[Client] ⏳ 等待 Publisher 開啟資料通道 (期待 track_alias={})...", expected_alias);
//     loop {
//         // 等待 Publisher 開啟資料流 (Uni Stream)
//         let stream = connection.accept_uni().await?;
//         info!("[Client] 🚪 Publisher 已開啟資料通道，準備讀取 Object...");

//         let stream_handler = RecvDataStream::new(stream, pending_fetches.clone());
//         let mut handler = &stream_handler;
        
//         // 讀取這個流裡面的 Object
//         let (_next_handler, object) = handler.next_object().await;
//         if let Some(obj) = object {
//           info!("[Client] 📦 收到 Object! track_alias={}", obj.track_alias);
//           if obj.track_alias == expected_alias {
//               let payload = obj.payload.unwrap_or_default().to_vec();
//               return Ok(payload);
//           } else {
//             info!("[Client] ⚠️ 收到的 track_alias 不符，忽略並繼續等待...");
//           }
//         } else {
//           info!("[Client] ❌ 通道被關閉，沒有讀到任何 Object！");
//         }
//     }
// }

// [YC] add


/// Subscribe to one track on its own bidirectional request stream. Returns the
/// assigned track alias and the request-stream handler, which the caller keeps
/// alive for the subscription's lifetime.
async fn subscribe_track(
  connection: &Arc<TransportConnection>,
  namespace: &str,
  track_name: &str,
  request_id: u64,
  subscriber_priority: u8,
  group_order: GroupOrder,
  forward: bool,
) -> Result<(u64, ControlStreamHandler)> {
  let ns = Tuple::from_utf8_path(namespace);
  info!(
    "Subscribing to track: {}/{} (request_id={}, priority={}, forward={})",
    namespace, track_name, request_id, subscriber_priority, forward
  );
  let subscribe = Subscribe::new_latest_object(
    request_id,
    ns,
    TupleField::from_utf8(track_name),
    vec![
      MessageParameter::new_subscriber_priority(subscriber_priority),
      MessageParameter::new_group_order(group_order),
      MessageParameter::new_forward(forward),
    ],
  );

  // A request opens its own bidi stream, beginning with SUBSCRIBE; the response
  // comes back on the same stream.
  let (send, recv) = connection.open_bi().await?;
  let mut request_stream = ControlStreamHandler::new(send, recv);
  request_stream
    .send(&ControlMessage::Subscribe(Box::new(subscribe)))
    .await
    .map_err(|e| anyhow::anyhow!("Failed to send SUBSCRIBE: {:?}", e))?;

  match request_stream.next_message().await {
    Ok(ControlMessage::SubscribeOk(m)) => {
      info!(
        "Subscribed: track={} track_alias={}",
        track_name, m.track_alias
      );
      Ok((m.track_alias, request_stream))
    }
    Ok(m) => anyhow::bail!("Expected SubscribeOk for {}, got {:?}", track_name, m),
    Err(e) => anyhow::bail!("Failed waiting for SubscribeOk for {}: {:?}", track_name, e),
  }
}

pub struct SubscribeConfig {
  pub namespace: String,
  pub track_name: String,
  pub delivery_mode: DeliveryMode,
  pub duration: u64,
  pub subscriber_priority: u8,
  pub group_order: GroupOrder,
  pub extra_track: Option<(String, u8)>,
  pub forward: bool,
  pub joining_fetch: bool,
  pub joining_start: u64,
  pub joining_type: FetchType,
  pub update_forward_after: u64,
}

/// Issue a Joining FETCH referencing an existing subscription and log the
/// response (FETCH_OK when accepted, REQUEST_ERROR — e.g. INVALID_RANGE for a
/// non-forwarding subscription — when rejected).
async fn send_joining_fetch(
  connection: &Arc<TransportConnection>,
  joining_request_id: u64,
  joining_start: u64,
  fetch_type: FetchType,
) -> Result<()> {
  let request_id = 2u64;
  let parameters = vec![MessageParameter::new_subscriber_priority(200)];
  let fetch = Fetch::new_joining(
    request_id,
    fetch_type,
    joining_request_id,
    joining_start,
    parameters,
  )
  .map_err(|e| anyhow::anyhow!("Failed to build joining FETCH: {}", e))?;

  info!(
    "Sending Joining FETCH: type={:?} joining_request_id={} joining_start={}",
    fetch_type, joining_request_id, joining_start
  );

  let (send, recv) = connection.open_bi().await?;
  let mut request_stream = ControlStreamHandler::new(send, recv);
  request_stream
    .send(&ControlMessage::Fetch(Box::new(fetch)))
    .await
    .map_err(|e| anyhow::anyhow!("Failed to send joining FETCH: {:?}", e))?;

  match request_stream.next_message().await {
    Ok(ControlMessage::FetchOk(m)) => {
      info!(
        "Joining FETCH accepted: FetchOk end_location={:?}",
        m.end_location
      );
    }
    Ok(ControlMessage::RequestError(m)) => {
      error!("Joining FETCH rejected: RequestError {:?}", m);
    }
    Ok(m) => info!("Joining FETCH response: {:?}", m),
    Err(e) => error!("Joining FETCH: error reading response: {:?}", e),
  }
  Ok(())
}

/// SUBSCRIBE_TRACKS for a namespace prefix: send the request on a bidi stream
/// and log the response-stream messages (REQUEST_OK, and PUBLISH_BLOCKED when
/// the relay runs out of streams). Forwarded PUBLISH messages arrive on the
/// control stream and are observed via the relay logs.
pub async fn run_subscribe_tracks(
  moq: MoqConnection,
  namespace: String,
  duration: u64,
) -> Result<()> {
  let connection = moq.connection.clone();
  let prefix = Tuple::from_utf8_path(&namespace);
  info!("SUBSCRIBE_TRACKS for namespace prefix: {}", namespace);

  let (send, recv) = connection.open_bi().await?;
  let mut request_stream = ControlStreamHandler::new(send, recv);
  let sub_tracks = SubscribeTracks::new(0, prefix, vec![]);
  request_stream
    .send(&ControlMessage::SubscribeTracks(Box::new(sub_tracks)))
    .await
    .map_err(|e| anyhow::anyhow!("Failed to send SUBSCRIBE_TRACKS: {:?}", e))?;

  let reader = tokio::spawn(async move {
    loop {
      match request_stream.next_message().await {
        Ok(ControlMessage::RequestOk(_)) => info!("SUBSCRIBE_TRACKS: received RequestOk"),
        Ok(ControlMessage::PublishBlocked(m)) => info!(
          "SUBSCRIBE_TRACKS: received PUBLISH_BLOCKED for namespace_suffix={:?} track_name={:?}",
          m.track_namespace_suffix, m.track_name
        ),
        Ok(other) => info!("SUBSCRIBE_TRACKS: received {:?}", other.get_type()),
        Err(e) => {
          info!("SUBSCRIBE_TRACKS response stream ended: {:?}", e);
          break;
        }
      }
    }
  });
  
  // Each forwarded track arrives as a PUBLISH on its own bidi stream; log it and
  // answer REQUEST_OK.
  let conn = connection.clone();
  tokio::spawn(async move {
    loop {
      match conn.accept_bi().await {
        Ok((send, recv)) => {
          tokio::spawn(async move {
            let mut handler = ControlStreamHandler::new(send, recv);
            match handler.next_message().await {
              Ok(ControlMessage::Publish(m)) => {
                info!(
                  "SUBSCRIBE_TRACKS: received PUBLISH for {:?}/{:?}",
                  m.track_namespace, m.track_name
                );
                let _ = handler
                  .send(&ControlMessage::RequestOk(Box::new(RequestOk::new(vec![]))))
                  .await;
              }
              Ok(other) => info!("SUBSCRIBE_TRACKS: bidi stream got {:?}", other.get_type()),
              Err(e) => info!("SUBSCRIBE_TRACKS: bidi stream ended: {:?}", e),
            }
          });
        }
        Err(e) => {
          info!("SUBSCRIBE_TRACKS: accept_bi ended: {:?}", e);
          break;
        }
      }
    }
  });

  if duration > 0 {
    tokio::time::sleep(tokio::time::Duration::from_secs(duration)).await;
  } else {
    let _ = reader.await;
  }
  info!("SUBSCRIBE_TRACKS complete");
  Ok(())
}

// Start from here: run() in subscriber.rs
pub async fn run(moq: MoqConnection, config: SubscribeConfig) -> Result<()> {
  info!("[YC] Start from here: run() in subscriber.rs");
  // Keep `moq` alive for the whole function: its control stream carries only
  // SETUP now, but must stay open for the session's lifetime. Subscriptions use
  // their own bidi request streams; objects arrive on uni streams.
  let connection = moq.connection.clone(); // 建立連線

  // =========================================================
  // 請求 Metadata
  // =========================================================
  info!("[Client] 正在發送 SUBSCRIBE 請求: metadata");
  let (meta_alias, meta_stream) = subscribe_track(
    &connection,
    &config.namespace,
    "metadata", // 請求檔案 1
    0, // request_id
    config.subscriber_priority,
    config.group_order,
    config.forward,
  ).await?;

  // 阻塞等待，直到完整收到 Metadata 檔案
  let meta_payload = receive_single_file(&connection, meta_alias).await?;
  info!("[Client] ✅ 成功收到 Metadata！內容: {}", String::from_utf8_lossy(&meta_payload));
  
  // 主動釋放資源 (取消訂閱)
  drop(meta_stream);

  // =========================================================
  // 解耦 Scheduler 與 Network 引擎
  // =========================================================
  // 建立一條通道，Scheduler 會把指令 (字串) 丟進來，Network 負責拿出來執行
  let (tx, mut rx) = tokio::sync::mpsc::channel::<String>(32);

  /* ----------------------- 啟動獨立的 Scheduler Task (背景執行) ---------------------- */
  tokio::spawn(async move {
      let total_chunks = 3; 
      let mut chunk_id = 0;

      while chunk_id < total_chunks {
          info!("[Scheduler] ⏳ 評估網路與視角... (睡 2 秒)");
          tokio::time::sleep(tokio::time::Duration::from_secs(1)).await;

          let target_track = format!("point_cloud_{}", chunk_id);
          info!("[Scheduler] 👉 決策出爐，下達指令: {}", target_track);

          // 透過通道把指令發送給網路引擎
          if tx.send(target_track).await.is_err() {
              info!("[Scheduler] 網路引擎已關閉，Scheduler 停止運作。");
              break;
          }
          chunk_id += 1;
      }
      info!("[Scheduler] 🏁 所有排程任務皆已發送完畢。");
  }); // 這裡 tx 會被自動 Drop，代表沒有新指令了

  /* ---------------------- 主執行緒：Network 引擎 (專心監聽指令並執行下載) --------------------- */
  let mut request_counter = 1;
  let mut worker_handles = Vec::new();

  // 當 Scheduler 結束且 tx 被 Drop 時，rx.recv() 會回傳 None，迴圈自動結束
  while let Some(target_track) = rx.recv().await {
      info!("[Network] 📡 收到排程指令，準備向 Server 請求: {}", target_track);

      let request_id = request_counter; 
      request_counter += 1;
      
      // 準備要搬進去獨立執行緒的變數 (因為要跨執行緒，需要 clone)
      let conn_clone = connection.clone();
      let ns = config.namespace.clone();
      let priority = config.subscriber_priority;
      let order = config.group_order;
      let forward = config.forward;

      // 啟動一個全新的下載工人！主迴圈不會被卡住，直接去等下一個指令！
      let handle = tokio::spawn(async move {
          match subscribe_track(
              &conn_clone, 
              &ns, 
              &target_track, 
              request_id, 
              priority, 
              order, 
              forward
          ).await {Ok((layer_alias, layer_stream)) => {
                  // 在這個獨立的執行緒裡慢慢等下載
                  match receive_single_file(&conn_clone, layer_alias).await {
                      Ok(payload) => {
                          info!("[Network Worker] ✅ 成功下載 {}！大小: {} bytes", target_track, payload.len());
                          // 把 u8 陣列變成你要的 f32 陣列格式！
                          info!("[Network Worker] 🧠 正在記憶體中解析 PLY 格式...");
                          if let Some((flat_buffer, num_points, _)) = parse_ply_from_memory(&payload) {
                            info!("[Renderer 預備] 🎉 成功將 {} 解析為 {} 顆高斯球 (Buffer size: {})！", 
                                  target_track, num_points, flat_buffer.len());
                            
                            // 🚀 這裡的 flat_buffer 就是你要的 Vec<f32> 格式了！
                            // 接下來你就可以把它傳給負責繪圖的 Thread (例如 WGPU)
                            
                          } else {
                            error!("[Renderer 預備] ❌ 解析 {} 失敗！資料格式可能錯誤。", target_track);
                          }
                      }
                      Err(e) => error!("下載 {} 失敗: {:?}", target_track, e),
                  }
                  // 下載完主動關閉通道
                  drop(layer_stream);
                  info!("[Network Worker] 🗑️ 已主動關閉 {} 訂閱通道。", target_track);
              }
              Err(e) => error!("訂閱 {} 失敗: {:?}", target_track, e),
          }
      });
      
      // 記錄工人的追蹤碼
      worker_handles.push(handle);
  }

  info!("[Network] 🛑 Scheduler 已下班 (無新指令)，等待所有工人將下載任務完成...");
  
  // 等待所有工人執行緒結束
  for handle in worker_handles {
      let _ = handle.await;
  }

  info!("[Client] 🎉 所有點雲 Chunk 皆已安全接收完畢，完美結束連線！");
  Ok(())
}

async fn receive_datagrams(
  connection: &Arc<TransportConnection>,
  track_alias: u64,
  duration: u64,
) -> Result<()> {
  info!("Listening for datagrams...");

  let connection_clone = connection.clone();
  let datagram_task = tokio::spawn(async move {
    let mut stats = ReceptionStats::new();

    loop {
      match connection_clone.receive_datagram().await {
        Ok(datagram) => {
          let mut bytes_mut = datagram.clone();

          match Datagram::deserialize(&mut bytes_mut) {
            Ok(obj) => {
              if obj.track_alias != track_alias {
                debug!(
                  "Ignoring datagram for different track_alias: {}",
                  obj.track_alias
                );
                continue;
              }

              // Sanity check
              if obj.group_id >= 10000 || obj.object_id >= 10000 {
                error!(
                  "Invalid datagram values: group={}, object={}",
                  obj.group_id, obj.object_id
                );
                stats.record_parse_error();
                continue;
              }

              let sequence_ok = stats.record_object(obj.group_id, obj.object_id);

              if should_log(stats.total_received) || !sequence_ok {
                info!(
                  "Received datagram {}: group={}, object={}, size={} bytes, elapsed={}ms, seq={}",
                  stats.total_received,
                  obj.group_id,
                  obj.object_id,
                  obj.payload.as_ref().map_or(0, |p| p.len()),
                  stats.elapsed_ms(),
                  if sequence_ok { "OK" } else { "GAP" }
                );
              } else {
                debug!(
                  "Received datagram {}: group={}, object={}, seq=OK",
                  stats.total_received, obj.group_id, obj.object_id
                );
              }
            }
            Err(e) => {
              error!("Failed to parse datagram: {:?}", e);
              stats.record_parse_error();
            }
          }
        }
        Err(e) => {
          info!("Datagram receive ended: {:?}", e);
          break;
        }
      }
    }

    stats.report();
    stats
  });

  if duration > 0 {
    tokio::time::sleep(tokio::time::Duration::from_secs(duration)).await;
    info!("Duration elapsed, closing connection...");
    connection.close(0u32, b"Done");
  }

  let stats = datagram_task.await?;
  info!(
    "Subscriber finished: received={}, errors={}, gaps={}",
    stats.total_received, stats.parse_errors, stats.sequence_gaps
  );

  Ok(())
}

async fn receive_streams(
  connection: &Arc<TransportConnection>,
  primary_alias: u64,
  extra_alias: Option<(String, u64)>,
  duration: u64,
) -> Result<()> {
  info!("Listening for incoming streams...");

  // Build a map from track_alias → label for log output
  let mut alias_to_label = std::collections::HashMap::new();
  alias_to_label.insert(primary_alias, format!("alias={primary_alias}(primary)"));
  if let Some((ref name, alias)) = extra_alias {
    alias_to_label.insert(alias, format!("alias={alias}({name})"));
  }
  let alias_to_label = Arc::new(alias_to_label);

  let pending_fetches = Arc::new(RwLock::new(BTreeMap::new()));
  let conn = connection.clone();
  let pending_fetches_clone = pending_fetches.clone();

  let stream_task = tokio::spawn(async move {
    let mut stats = ReceptionStats::new();

    loop {
      match conn.accept_uni().await {
        Ok(stream) => {
          let stream_handler = RecvDataStream::new(stream, pending_fetches_clone.clone());
          let mut handler = &stream_handler;

          loop {
            let (next_handler, object) = handler.next_object().await;
            match object {
              Some(obj) => {
                let sequence_ok = stats.record_object(obj.location.group, obj.location.object);
                let label = alias_to_label
                  .get(&obj.track_alias)
                  .map(|s| s.as_str())
                  .unwrap_or("unknown");

                if should_log(stats.total_received) || !sequence_ok {
                  info!(
                    "Received object {}: track={} group={}, object={}, seq={}",
                    stats.total_received,
                    label,
                    obj.location.group,
                    obj.location.object,
                    if sequence_ok { "OK" } else { "GAP" }
                  );
                } else {
                  debug!(
                    "Received object {}: track={} group={}, object={}",
                    stats.total_received, label, obj.location.group, obj.location.object
                  );
                }
                handler = next_handler;
              }
              None => {
                debug!("Stream closed");
                break;
              }
            }
          }
        }
        Err(e) => {
          info!("Stream accept ended: {:?}", e);
          break;
        }
      }
    }

    stats.report();
    stats
  });

  if duration > 0 {
    tokio::time::sleep(tokio::time::Duration::from_secs(duration)).await;
    info!("Duration elapsed, closing connection...");
    connection.close(0u32, b"Done");
  }

  let stats = stream_task.await?;
  info!(
    "Subscriber finished: received={}, errors={}, gaps={}",
    stats.total_received, stats.parse_errors, stats.sequence_gaps
  );

  Ok(())
}

