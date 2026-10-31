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

mod network_io;
mod stream_dispatcher;

use network_io::{fetch_track, receive_single_file, subscribe_track};
use stream_dispatcher::{
    PendingFetches, PendingPayload, StreamRoutes, TileRegistry, register_route, send_or_defer,
    spawn_stream_dispatcher,
};

use crate::cli::DeliveryMode;
use crate::connection::MoqConnection;
use crate::scene_model::{
    DownloadStatusMap, FrameData, LayerFormat, LayerStatus, NetworkCommand, SceneChunk,
    SceneMetadata,
};
use crate::stats::{DownloadLogEntry, RenderLogEntry, print_render_summary, save_depth_preview};
use anyhow::Result;
use moqtail::model::common::tuple::Tuple;
use moqtail::model::control::constant::{FetchType, GroupOrder};
use moqtail::model::control::control_message::ControlMessage;
use moqtail::model::control::request_ok::RequestOk;
use moqtail::model::control::request_update::RequestUpdate;
use moqtail::model::control::subscribe_tracks::SubscribeTracks;
use moqtail::transport::connection::TransportConnection;
use moqtail::transport::control_stream_handler::ControlStreamHandler;
use moqtail::transport::data_stream_handler::RecvDataStream;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::sync::{RwLock, Mutex as TokioMutex, watch};
use tracing::{error, info, warn};

// [YC] add
use std::io::Write;
use std::time::{Duration, Instant};
use std::thread;
use std::collections::{HashMap, VecDeque};
use tokio::sync::mpsc as tokio_mpsc;
use std::sync::mpsc as std_mpsc;
use serde_json;

// Scheduler
use crate::scheduler::my_custom_scheduler;
use crate::camera_math::view_matrix_to_quat;
use crate::viewport_predictor::ViewportSample;
use crate::network_predictor::NetworkSample;

use minifb::{Key, Window, WindowOptions}; // For player

// Decoder
use crate::decoders::{Decoder, DecoderRegistry, parse_layer_payload};

// NeRF trace loading
use crate::nerf_trace::load_traces_from_nerf_json;

// Renderer backends
use crate::renderers::{RendererBackend, create_renderer};


fn describe_chunk(chunk: &SceneChunk) -> String {
    match chunk {
        SceneChunk::Gaussians { num_points, resolution, .. } => {
            format!("{} 點, resolution={}", num_points, resolution)
        }
        SceneChunk::Mesh { verts, faces, .. } => {
            format!("{} 頂點, {} 個面片", verts.len() / 3, faces.len() / 3)
        }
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
  pub window: bool, // [YC] add: view directly or save as images
  pub output_dir: String, // [YC] add: output directory for saving images
  pub is_guard: bool, // [YC] add: if the subscriber is a guard
  pub use_fetch: bool, // [YC] add: if the subscriber uses FETCH
  pub fps: u32,
  pub width: u32,
  pub height: u32,
  pub max_points: usize,
  pub request_policy: String,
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

// [YC]: Start from here: run() in subscriber.rs
pub async fn run(moq: MoqConnection, config: SubscribeConfig) -> Result<()> {
    info!("[YC] Start from here: run() in subscriber.rs");

    // =========================================================
    // Setup parameters
    // =========================================================
    
    // Scheduler parameters
    let window_size = 30;
    
    // Rendering
    let target_fps = config.fps;
    let width = config.width;
    let height = config.height;
    let max_total_points = config.max_points; // --max-points (default 50M); preallocated on the GPU
    let floats_per_point = 59;

    // User Traces
    // let trace_path = "/home/syjintw/Desktop/dataset/traces/trace1.json";
    // let trace_path = "/home/syjintw/Desktop/dataset/traces/trace2.json";
    let trace_path = &std::env::var("MOQ_TRACE_PATH").unwrap_or("/home/syjintw/Desktop/dataset/traces/transform_train.json".into());
    // let trace_path = "/home/syjintw/Desktop/dataset/traces/transform_train_repeat5.json";
    
    let trace_list = load_traces_from_nerf_json(trace_path, height as f32 / width as f32, target_fps)
        .unwrap_or_else(|e| panic!("無法解析 NeRF JSON 相機軌跡檔案！{}", e));
    println!("[Rust] 成功解析 JSON Trace，總共包含 {} 個 Frames。", trace_list.len());


    info!("[Client] 開始系統啟動...");
    
    // =========================================================
    // Network Connection
    // =========================================================
    // Connect to the MOQ server
    // Keep `moq` alive for the whole function: its control stream carries only
    // SETUP now, but must stay open for the session's lifetime. Subscriptions use
    // their own bidi request streams; objects arrive on uni streams.
    let connection = moq.connection.clone(); // 建立連線
  
    // =========================================================
    // 初始化所有過橋通道 (Channels)
    // =========================================================
    // [通道 A] Scheduler -> Network Engine (下指令)
    let (tx_req, mut rx_req) = tokio_mpsc::channel::<NetworkCommand>(32);
    // [通道 B] Network Worker -> Render Thread (傳送解析好的點雲或網格)
    let (tx_data, rx_data) = std_mpsc::channel::<SceneChunk>();
    // [通道 C] Render Thread -> Window/Save Thread：watch channel，永遠只存「最新畫面」
    let (frame_tx, frame_rx) = watch::channel::<Option<Arc<FrameData>>>(None);
    let frame_rx_window = frame_rx.clone();
    let frame_rx_save = frame_rx.clone();
    let render_done = Arc::new(AtomicBool::new(false));
    let render_done_window = render_done.clone();
    let render_done_save = render_done.clone();
    // [通道 D] Render Thread -> Scheduler (傳送即時的相機視角 Trace，含旋轉)
    let (tx_trace, mut rx_trace) = tokio_mpsc::unbounded_channel::<ViewportSample>();
    // [通道 D2] Network Worker -> Scheduler (傳送即時網路狀況樣本)
    let (tx_netstat, rx_netstat) = tokio_mpsc::unbounded_channel::<NetworkSample>();
    // [通道 E] Network Worker -> Log Thread
    let (tx_log, rx_log) = std_mpsc::channel::<DownloadLogEntry>();
    // [通道 F] Render Thread -> Render Log Thread
    let (tx_render_log, rx_render_log) = std_mpsc::channel::<RenderLogEntry>();
    
    let output_dir = config.output_dir.clone() + "/raw"; 
    std::fs::create_dir_all(&output_dir).unwrap_or_else(|e| {
        error!("無法建立輸出資料夾 {}: {:?}", output_dir, e);
    });

    // Streaming log
    let log_path = format!("{}/download_log.csv", config.output_dir);
    thread::spawn(move || {
        let mut wtr = csv::Writer::from_path(&log_path).expect("無法建立 log 檔案");
        while let Ok(entry) = rx_log.recv() {
            let _ = wtr.serialize(&entry);
            let _ = wtr.flush(); // 即時 flush，方便邊跑邊尾看
        }
        info!("[Log Worker] Log 執行緒安全下班！");
    });

    // Rendering log
    let render_log_path = format!("{}/render_log.csv", config.output_dir);
    thread::spawn(move || {
        let mut wtr = csv::Writer::from_path(&render_log_path).expect("無法建立 render log 檔案");
        while let Ok(entry) = rx_render_log.recv() {
            let _ = wtr.serialize(&entry);
            let _ = wtr.flush();
        }
        info!("[Render Log Worker] Log 執行緒安全下班！");
    });

    // =========================================================
    // 請求 Metadata (同步等待)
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
    let (meta_payload, _) = receive_single_file(&connection, meta_alias).await?;
    drop(meta_stream);
    
    info!("[Client] 成功收到 Metadata 字節 (大小: {} bytes)，準備解析...", meta_payload.len());

    // 將 JSON 字節解析為 Rust 結構體
    let scene_metadata = match serde_json::from_slice::<SceneMetadata>(&meta_payload) {
      Ok(meta) => {
        info!("[Client] 成功解析 Metadata！場景: {}, 總 Tile 數: {}", meta.scene_id, meta.total_tiles);
        meta
      }
      Err(e) => {
        error!("[Client] 解析 Metadata 失敗，JSON 格式可能不符: {:?}", e);
        // 由於 Metadata 是整個系統的命脈，解析失敗應該直接中斷連線
        return Err(anyhow::anyhow!("Metadata parsing failed: {}", e));
      }
    };

    let track_meta: Arc<HashMap<String, (String, u32, Vec<u32>, String)>> = Arc::new(
        scene_metadata.tiles.iter()
            .flat_map(|t| {
                let tile_id = t.tile_id.clone();
                t.layers.iter().map(move |l| {
                    (l.track_name.clone(), (tile_id.clone(), l.layer_id, l.dependency.clone(), l.codec.clone()))
                })
            })
            .collect()
        );
    info!("[Client] 已建立 track_name -> (tile_id, layer_id) 對照表，共 {} 筆", track_meta.len());
    
    info!("[Client] 是否為守護者: {}", config.is_guard);
    if config.is_guard {
        return run_guard(connection, scene_metadata, track_meta).await;
    }

    let tile_registry: Arc<TokioMutex<TileRegistry>> = Arc::new(TokioMutex::new(TileRegistry::default()));
    let decoder_registry: Arc<DecoderRegistry> = Arc::new(DecoderRegistry::new());
    let download_status: DownloadStatusMap = Arc::new(TokioMutex::new(HashMap::new()));
    let stream_routes: StreamRoutes = Arc::new(TokioMutex::new(HashMap::new()));
    let pending_fetches: PendingFetches = Arc::new(RwLock::new(BTreeMap::new()));
    let fetch_routes: StreamRoutes = Arc::new(TokioMutex::new(HashMap::new()));
    let rx_bytes = Arc::new(std::sync::atomic::AtomicU64::new(0));
    spawn_stream_dispatcher(
        connection.clone(),
        stream_routes.clone(),
        pending_fetches.clone(),
        fetch_routes.clone(),
        rx_bytes.clone(),
    );

    // Client bandwidth estimate: bytes received on the connection per 500 ms, sampled only while some layer was
    // outstanding at both ends of the window (an idle link would otherwise read as a slow one). Replaces the per-layer
    // size / decode time, which read 10-40 Gbps because the dispatcher hands over the whole file at once.
    {
        let (rx_bytes, status, tx) = (rx_bytes.clone(), download_status.clone(), tx_netstat.clone());
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(Duration::from_millis(500));
            let (mut last_t, mut last_b, mut was_busy) = (Instant::now(), 0u64, false);
            loop {
                tick.tick().await;
                let busy = status.lock().await.values().any(|s| matches!(s, LayerStatus::Requested | LayerStatus::Downloading));
                let (t, b) = (Instant::now(), rx_bytes.load(Ordering::Relaxed));
                if busy && was_busy {
                    let timestamp_ms = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() as f64;
                    let throughput_mbps = (b - last_b) as f64 * 8.0 / (t - last_t).as_secs_f64() / 1e6;
                    if tx.send(NetworkSample { timestamp_ms, throughput_mbps, rtt_ms: 0.0 }).is_err() {
                        break;
                    }
                }
                (last_t, last_b, was_busy) = (t, b, busy);
            }
        });
    }

    // =========================================================
    // Thread 1: 啟動 Save Worker (獨立 OS Thread，避免存檔卡頓)
    // =========================================================
    let output_thread_handle = if config.window {
        info!("[Client] 啟動 Window Player 模式...");
        thread::spawn(move || {
            let mut window = Window::new(
                "3DGS Streaming Player - MOQtail",
                width as usize,
                height as usize,
                WindowOptions::default(),
            ).expect("無法開啟播放器視窗！");

            window.limit_update_rate(Some(std::time::Duration::from_micros(16600)));

            let mut window_buffer = vec![0u32; (width * height) as usize];

            loop {
                if !window.is_open() || window.is_key_down(Key::Escape) {
                    info!("[Player] 🛑 視窗被關閉，停止播放。");
                    break;
                }

                let maybe_frame = frame_rx_window.borrow().clone();
                if let Some(frame) = maybe_frame {
                    for i in 0..(width * height) as usize {
                        let r = frame.rgb[i * 3] as u32;
                        let g = frame.rgb[i * 3 + 1] as u32;
                        let b = frame.rgb[i * 3 + 2] as u32;
                        window_buffer[i] = (r << 16) | (g << 8) | b;
                    }
                    window.update_with_buffer(&window_buffer, width as usize, height as usize).unwrap();
                } else {
                    window.update();
                }

                if render_done_window.load(Ordering::Relaxed) {
                    info!("[Player] Render 已結束，安全下班！");
                    break;
                }
            }

            info!("[Player] 播放器安全下班！");
        })
    } else {
        info!("[Client] 啟動 Save to File 模式...");

        let output_dir = output_dir.clone();
        thread::spawn(move || {
            let save_interval = Duration::from_secs_f64(1.0 / target_fps as f64);
            let mut output_frame_counter: usize = 0;

            loop {
                let tick_start = Instant::now();

                let maybe_frame = frame_rx_save.borrow().clone();
                if let Some(frame) = maybe_frame {
                    let file_name = format!("{}/frame_{:04}.png", output_dir, frame.trace_index);
                    let _ = image::save_buffer(
                        &file_name,
                        &frame.rgb,
                        width as u32,
                        height as u32,
                        image::ColorType::Rgb8,
                    );

                    if let Some(ref depth) = frame.depth {
                        let raw_name = format!("{}/depth_{:04}.bin", output_dir, output_frame_counter);
                        if let Err(e) = std::fs::write(&raw_name, bytemuck::cast_slice(depth)) {
                            error!("[Save Worker] 寫入 {} 失敗: {:?}", raw_name, e);
                        }
                        save_depth_preview(&output_dir, output_frame_counter, depth, width as usize, height as usize);
                    }

                    info!("[Save Worker] Frame {} 已存檔 (對應 trace_index={})", output_frame_counter, frame.trace_index);
                    output_frame_counter += 1;
                }

                if render_done_save.load(Ordering::Relaxed) {
                    info!("[Save Worker] Render 已結束，安全下班！");
                    break;
                }

                let elapsed = tick_start.elapsed();
                if elapsed < save_interval {
                    thread::sleep(save_interval - elapsed);
                }
            }

            info!("[Save Worker] 所有圖片皆已存檔完畢，安全下班！");
        })
    };

    // 先把 Metadata 的資訊拷貝出來
    let rasterizer_type = scene_metadata.rasterizer.backend.clone();
    let rasterizer_params = serde_json::Value::Null;
    
    // Scheduler 的視錐測試需要 FOV，這是相機的固定內部參數 (跟預測的 position/rotation 無關)，
    // 從 trace_list 隨便拿一筆即可 (目前假設整段 trace 用同一組 FOV，跟 render loop 的假設一致)。
    let (tan_fovx, tan_fovy) = trace_list
        .first()
        .map(|t| (t.tan_fovx, t.tan_fovy))
        .unwrap_or((1.0, 1.0));

    // =========================================================
    // Thread 2: 啟動 Scheduler (要完 3 個 Chunk 後進入空轉)
    // =========================================================
    let download_status_for_scheduler = download_status.clone();
    let policy = crate::request_policy::from_name(&config.request_policy);
    let initial_viewport = trace_list.first().map(|t| ViewportSample {
        position: t.cam_pos,
        rotation: view_matrix_to_quat(&t.view_matrix),
        timestamp_ms: 0.0,
    });
    tokio::spawn(async move {
        crate::scheduler::viewport_aware_scheduler(
            scene_metadata,
            rx_trace,
            rx_netstat,
            tx_req,
            download_status_for_scheduler,
            Box::new(crate::viewport_predictor::LinearExtrapolationPredictor::default()),
            Box::new(crate::network_predictor::MovingAverageNetworkPredictor::default()),
            tan_fovx,
            tan_fovy,
            1.0, // budget_factor: 1.0 = 100% 預測頻寬，之後可調 0.9/1.1 做實驗
            policy,
            initial_viewport,
        ).await;
        
        // Old baseline schedulers (for testing):
        // my_custom_scheduler(scene_metadata, rx_trace, tx_req, download_status_for_scheduler).await;
        // crate::scheduler::dependency_gating_test_scheduler(scene_metadata, rx_trace, tx_req, download_status_for_scheduler).await;
        // crate::scheduler::base_first_in_order_scheduler(scene_metadata, rx_trace, tx_req, download_status_for_scheduler).await;
    });

    // =========================================================
    // Thread 3: 啟動 Render Thread (只管畫圖)
    // =========================================================
    let render_thread_handle = thread::spawn(move || {

        let mut rgb_buffer = vec![0u8; (width * height * 3) as usize];
        
        // 動態選擇渲染引擎！(工廠模式，實際的 match 邏輯在 renderers::create_renderer 裡)
        let mut renderer: Box<dyn RendererBackend> = match create_renderer(rasterizer_type, width as u32, height as u32) {
            Some(r) => r,
            None => return,
        };

        // Mesh 後端會多輸出一張線性深度圖
        let mut depth_buffer = renderer
            .produces_depth()
            .then(|| vec![0f32; (width * height) as usize]);

        // 透過 Trait 初始化 GPU，完全不需要寫 unsafe
        renderer.init(max_total_points, floats_per_point);

        // --- 階段 1: 冷啟動等待 (信任 Scheduler 會發出請求) ---
        info!("[Render] 正在阻塞等待初始資料 (等待 Scheduler 觸發網路下載)...");
        // 這裡會卡死，直到 Network 收到第一個 layer 並送過來
        if let Ok(chunk) = rx_data.recv() {
            info!("[Render] 收到初始資料，上傳至 GPU ({})...", describe_chunk(&chunk));
            renderer.upload(chunk);
        }

        // --- 階段 2: 30 FPS 即時渲染迴圈 ---
        info!("[Render] 進入 {} FPS 渲染迴圈...", target_fps);
        let session_start = Instant::now();
        let mut all_entries: Vec<RenderLogEntry> = Vec::new();
        let mut last_rendered_index: Option<usize> = None;

        loop {
            let elapsed = session_start.elapsed().as_secs_f64();
            let target_index = (elapsed * target_fps as f64) as usize;

            if target_index >= trace_list.len() {
                info!("[Render] 已達到 trace 尾端，播放結束。");
                break;
            }

            if Some(target_index) == last_rendered_index {
                let next_frame_time = (last_rendered_index.unwrap() + 1) as f64 / target_fps as f64;
                let now = session_start.elapsed().as_secs_f64();
                if next_frame_time > now {
                    thread::sleep(Duration::from_secs_f64(next_frame_time - now).min(Duration::from_millis(5)));
                }
                continue;
            }

            let skipped = last_rendered_index
                .map(|prev| target_index.saturating_sub(prev + 1))
                .unwrap_or(0);
            if skipped > 0 {
                warn!("[Render] 跳過了 {} 帧 trace（從 {:?} 跳到 {}）", skipped, last_rendered_index, target_index);
            }

            let trace = &trace_list[target_index];
            let wall_clock_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH).unwrap().as_millis();

            let _ = tx_trace.send(ViewportSample {
                position: trace.cam_pos,
                rotation: view_matrix_to_quat(&trace.view_matrix),
                timestamp_ms: wall_clock_ms as f64,
            });

            let upload_start = Instant::now();
            let mut upload_count = 0;
            while let Ok(chunk) = rx_data.try_recv() {
                info!("[Render] 背景收到新資料，正在更新 GPU ({})...", describe_chunk(&chunk));
                renderer.upload(chunk);
                upload_count += 1;
            }
            let upload_ms = upload_start.elapsed().as_secs_f64() * 1000.0;

            let render_start = Instant::now();
            renderer.render(
                target_index as i32,
                &mut rgb_buffer,
                depth_buffer.as_deref_mut(),
                width as i32, height as i32,
                &trace.view_matrix,
                &trace.full_proj_matrix,
                &trace.cam_pos,
                trace.tan_fovx, trace.tan_fovy,
            );
            let render_ms = render_start.elapsed().as_secs_f64() * 1000.0;

            // 直接覆寫最新畫面，不等任何消費端
            let frame = Arc::new(FrameData {
                rgb: rgb_buffer.clone(),
                depth: depth_buffer.clone(),
                trace_index: target_index,
            });
            let _ = frame_tx.send(Some(frame));

            all_entries.push(RenderLogEntry {
                trace_index: target_index,
                expected_time_sec: target_index as f64 / target_fps as f64,
                timestamp_ms: wall_clock_ms,
                render_ms,
                upload_count,
                upload_ms,
            });
            let _ = tx_render_log.send(all_entries.last().unwrap().clone());

            last_rendered_index = Some(target_index);
        }

        renderer.free();
        render_done.store(true, Ordering::Relaxed);
        info!("[Render] 渲染迴圈結束！");
        print_render_summary(&all_entries, session_start.elapsed(), target_fps);
    });

    
    // =========================================================
    // Thread 4: 主迴圈：Network Engine (專心處理網路請求與任務管理)
    // =========================================================
    let mut request_counter = 1;
    let mut active_tasks: HashMap<String, tokio::task::JoinHandle<()>> = HashMap::new();
    
    // 只要 Scheduler 或 Render 發送指令過來，這裡就會觸發
    while let Some(command) = rx_req.recv().await {
        match command {
            NetworkCommand::Subscribe { track_name, priority, resolution, format } => {
                info!("[Network Engine] 啟動下載任務: {} (format={:?})", track_name, format);
                
                let req_id = request_counter;
                request_counter += 1;
                
                let conn_clone = connection.clone();
                let ns = config.namespace.clone();
                let tx_data_clone = tx_data.clone();
                let tx_log_clone = tx_log.clone();
                let track_clone = track_name.clone();
                let tile_registry_clone = tile_registry.clone();
                let decoder_registry_clone = decoder_registry.clone();
                let download_status_clone = download_status.clone();
                let stream_routes_clone = stream_routes.clone();
                let pending_fetches_clone = pending_fetches.clone();
                let fetch_routes_clone = fetch_routes.clone();
                let relay_url = "unknown".to_string();
                let (tile_id, layer_id, dependency, codec) = track_meta.get(&track_name).cloned()
                    .unwrap_or(("unknown".into(), 0, vec![], "raw".into()));
                let order = config.group_order;
                let forward = config.forward;
                let use_fetch = config.use_fetch;
                
                {
                    let mut st = download_status.lock().await;
                    // The scheduler can queue the same track twice: missed interval ticks fire back to back,
                    // before this loop has marked the first request. Both SUBSCRIBEs get the same track_alias
                    // from the relay, the second route replaces the first, and both workers fail with
                    // "channel 關閉". Skip a track that is already in flight or done; Failed may retry.
                    if matches!(
                        st.get(&(tile_id.clone(), layer_id)),
                        Some(LayerStatus::Requested | LayerStatus::Downloading | LayerStatus::Ready)
                    ) {
                        info!("[Network Engine] 略過重複請求: {}", track_name);
                        continue;
                    }
                    st.insert((tile_id.clone(), layer_id), LayerStatus::Requested);
                }

                // 派一個 Worker 去處理網路下載
                let handle = tokio::spawn(async move {
                    let t0 = Instant::now();
                    let wall_clock_ms = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH).unwrap().as_millis();
                    
                    let fetch_result: Result<(Vec<u8>, Instant, Instant)> = if use_fetch {
                        // ===== FETCH 路徑：跟下面 SUBSCRIBE 一樣透過 dispatcher 分派，
                        // 不自己 accept_uni()，避免多個 track 同時走 FETCH 時互搶 stream =====
                        match fetch_track(&conn_clone, &ns, &track_clone, req_id, &pending_fetches_clone, &fetch_routes_clone).await {
                            Ok((payload, t_first_byte)) => Ok((payload, t0, t_first_byte)),
                            Err(e) => Err(e),
                        }
                    } else {
                        // ===== SUBSCRIBE 路徑：透過 dispatcher 分派，不自己 accept_uni() =====
                        match subscribe_track(&conn_clone, &ns, &track_clone, req_id, priority, order, forward).await {
                            Ok((layer_alias, stream)) => {
                                let t1 = Instant::now();
                                let mut rx_payload = register_route(&stream_routes_clone, layer_alias).await;
                                let payload = rx_payload.recv().await;
                                info!("[UNSUB-TIMING] track={} dropping SUBSCRIBE stream at {:?}", track_clone, Instant::now());
                                drop(stream);
                                {
                                    let mut map = stream_routes_clone.lock().await;
                                    map.remove(&layer_alias);
                                }
                                match payload {
                                    Some(p) => Ok((p, t1, Instant::now())),
                                    None => Err(anyhow::anyhow!(
                                        "[Dispatcher] track={} 沒有收到任何資料 (channel 關閉)",
                                        track_clone
                                    )),
                                }
                            }
                            Err(e) => Err(e),
                        }
                    };

                    // ===== 步驟 2：不管走哪條路徑收到資料，後續解碼/log/送進 GPU pipeline 完全一樣 =====
                    match fetch_result {
                        Ok((payload, t1, t_first_byte)) => {
                            info!("[Network Worker] 下載成功，正在解析 {} ({} bytes)", track_clone, payload.len());
                            {
                                let mut st = download_status_clone.lock().await;
                                st.insert((tile_id.clone(), layer_id), LayerStatus::Downloading);
                            }
                            let t_download_done = Instant::now();
                            let decoded_payload = match decoder_registry_clone.get(&codec) {
                                Some(decoder) => match decoder.decode(&payload) {
                                    Ok(bytes) => bytes,
                                    Err(e) => {
                                        error!("[Network Worker] {} 解碼失敗 (codec={}): {:?}", track_clone, codec, e);
                                        let mut st = download_status_clone.lock().await;
                                        st.insert((tile_id.clone(), layer_id), LayerStatus::Failed);
                                        return;
                                    }
                                },
                                None => {
                                    error!("[Network Worker] 找不到 codec={} 對應的 decoder，請確認 DecoderRegistry 有註冊", codec);
                                    let mut st = download_status_clone.lock().await;
                                    st.insert((tile_id.clone(), layer_id), LayerStatus::Failed);
                                    return;
                                }
                            };
                            let t3 = Instant::now();

                            let compressed_size = payload.len();
                            let decompressed_size = decoded_payload.len();
                            let subscribe_rtt_ms = (t1 - t0).as_secs_f64() * 1000.0;
                            let ttfb_ms = (t_first_byte - t1).as_secs_f64() * 1000.0;
                            let download_ms = (t3 - t_first_byte).as_secs_f64() * 1000.0;
                            let decode_ms = (t3 - t_download_done).as_secs_f64() * 1000.0;
                            let total_ms = (t3 - t0).as_secs_f64() * 1000.0;
                            let throughput_mbps = if download_ms > 0.0 {
                                (compressed_size as f64 * 8.0) / (download_ms / 1000.0) / 1_000_000.0
                            } else { 0.0 };
                            const CACHE_HIT_TTFB_THRESHOLD_MS: f64 = 5.0;
                            let cache_hit_guess = ttfb_ms < CACHE_HIT_TTFB_THRESHOLD_MS;

                            info!(
                                "[Network Worker] {} 解碼完成: {} bytes -> {} bytes (壓縮率 {:.2}x), 耗時 {:.2}ms",
                                track_clone, compressed_size, decompressed_size,
                                decompressed_size as f64 / compressed_size.max(1) as f64,
                                decode_ms
                            );

                            let _ = tx_log_clone.send(DownloadLogEntry {
                                timestamp_ms: wall_clock_ms,
                                track_name: track_clone.clone(),
                                tile_id: tile_id.clone(), layer_id, relay_url,
                                codec: codec.clone(),
                                subscribe_rtt_ms, ttfb_ms, download_ms, decode_ms, total_ms,
                                compressed_bytes: compressed_size,
                                decompressed_bytes: decompressed_size,
                                throughput_mbps, cache_hit_guess,
                            });

                            match format {
                                LayerFormat::LMGMesh => {
                                    {
                                        let mut reg = tile_registry_clone.lock().await;
                                        reg.base_mesh_bytes.insert(tile_id.clone(), decoded_payload.clone());
                                    }
                                    match parse_layer_payload(&decoded_payload, &format, resolution, tile_id.clone(), layer_id) {
                                        Some(chunk) => {
                                            send_or_defer(&tile_registry_clone, &tx_data_clone, tile_id.clone(), layer_id, dependency.clone(), PendingPayload::Ready(chunk)).await;
                                            let mut st = download_status_clone.lock().await;
                                            st.insert((tile_id.clone(), layer_id), LayerStatus::Ready);
                                        }
                                        None => {
                                            let mut st = download_status_clone.lock().await;
                                            st.insert((tile_id.clone(), layer_id), LayerStatus::Failed);
                                            error!("[Network Worker] {} mesh 解析失敗", track_clone);
                                        }
                                    }
                                }
                                LayerFormat::LMGGaussian => {
                                    info!("[Network Worker] {} 收到 LMGGaussian metadata，等待 tile={} 的 base mesh...", track_clone, tile_id);
                                    let payload = PendingPayload::NeedsMesh {
                                        metadata_bytes: decoded_payload.clone(),
                                        resolution,
                                    };
                                    send_or_defer(&tile_registry_clone, &tx_data_clone, tile_id.clone(), layer_id, dependency.clone(), payload).await;
                                    // 這裡不直接標記 Ready：真正的 3DGS 是否 derive 成功，
                                    // 要等 send_or_defer/check_pending 內部呼叫 derive_lmg_gaussians 才知道，
                                    // 目前架構下那條路徑沒有回傳值可以回報到這裡，先標記 Downloading，
                                    // 代表「metadata 已收到，等 base mesh 到位」。
                                    let mut st = download_status_clone.lock().await;
                                    st.insert((tile_id.clone(), layer_id), LayerStatus::Downloading);
                                }
                                _ => {
                                    match parse_layer_payload(&decoded_payload, &format, resolution, tile_id.clone(), layer_id) {
                                        Some(chunk) => {
                                            send_or_defer(&tile_registry_clone, &tx_data_clone, tile_id.clone(), layer_id, dependency.clone(), PendingPayload::Ready(chunk)).await;
                                            let mut st = download_status_clone.lock().await;
                                            st.insert((tile_id.clone(), layer_id), LayerStatus::Ready);
                                        }
                                        None => {
                                            let mut st = download_status_clone.lock().await;
                                            st.insert((tile_id.clone(), layer_id), LayerStatus::Failed);
                                            error!("[Network Worker] {} 的 PLY 解析失敗 (format={:?})，請檢查檔案格式。", track_clone, format);
                                        }
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            let mut st = download_status_clone.lock().await;
                            st.insert((tile_id.clone(), layer_id), LayerStatus::Failed);
                            error!("下載 {} 失敗: {:?}", track_clone, e);
                        }
                    }
                });

            active_tasks.insert(track_name, handle);
            }
            
            NetworkCommand::Drop { track_name } => {
                // 取出正在執行的任務並強制中止，釋放寶貴的網路頻寬！
                if let Some(handle) = active_tasks.remove(&track_name) {
                    info!("[Network Engine] 中止任務: {}", track_name);
                    handle.abort(); 
                    if let Some((tile_id, layer_id, _, _)) = track_meta.get(&track_name) {
                        let mut st = download_status.lock().await;
                        st.remove(&(tile_id.clone(), *layer_id));
                    }
                }
            }
            NetworkCommand::UpdatePriority { track_name, priority } => {
                info!("[Network Engine] 尚未實作 UpdatePriority: {} -> {}", track_name, priority);
            }
        }
    }

    // 等待殘餘的任務完成 (或被 abort 結束)
    for (_, handle) in active_tasks {
        let _ = handle.await;
    }
    
    info!("[Client] ⏳ 等待 Render Thread 完成渲染與 GPU 資源釋放...");
    let _ = render_thread_handle.join();

    // 等待存檔執行緒把 Channel 裡的圖片都消化完才准關機
    info!("[Client] ⏳ 等待 Save Worker 將所有圖片存入硬碟...");
    let _ = output_thread_handle.join();
    
    info!("[Client] 所有任務皆已完成，優雅關閉連線！");
    std::process::exit(0);
    Ok(())
}

async fn run_guard(
    connection: Arc<TransportConnection>,
    scene_metadata: SceneMetadata,
    track_meta: Arc<HashMap<String, (String, u32, Vec<u32>, String)>>,
) -> Result<()> {
    info!("[Guard] 啟動哨兵模式，準備訂閱全部 {} 個 track...", track_meta.len());

    let mut kept_streams: Vec<ControlStreamHandler> = Vec::new();
    let mut request_id_counter: u64 = 100; // 跟一般 client 的 request_id 分開，避免衝突

    for (track_name, (tile_id, layer_id, _dep, _codec)) in track_meta.iter() {
        let req_id = request_id_counter;
        request_id_counter += 1;

        match subscribe_track(
            &connection,
            "mymoqtail", // 或用你原本的 config.namespace
            track_name,
            req_id,
            0,   // priority
            GroupOrder::Ascending,
            true, // forward
        ).await {
            Ok((_track_alias, stream)) => {
                info!("[Guard] 已訂閱並保留 track={} (tile={} layer={})", track_name, tile_id, layer_id);
                kept_streams.push(stream); // 關鍵：不 drop，塞進 Vec 保留住
            }
            Err(e) => {
                error!("[Guard] 訂閱 track={} 失敗: {:?}", track_name, e);
            }
        }
    }

    info!("[Guard] 全部訂閱完成，共保留 {} 條 stream，哨兵進入常駐狀態...", kept_streams.len());

    info!(
        "[Guard] 全部訂閱完成，共保留 {} 條 stream，開始持續消費資料流...",
        kept_streams.len()
    );

    // 關鍵新增：統一的 uni-stream 消費迴圈
    // 所有 track 的 object 資料都是透過這條 connection 上陸續開啟的 uni-stream 送來的，
    // 必須持續 accept 並讀取，否則會卡住 relay -> guard 的 flow control。
    let pending_fetches = Arc::new(RwLock::new(BTreeMap::new()));
    let mut total_objects_drained: u64 = 0;
    let mut last_log_time = Instant::now();

    loop {
        match connection.accept_uni().await {
            Ok(stream) => {
                info!("[Guard-Drain] accepted a new uni-stream, spawning drain task");
                let pending_fetches_clone = pending_fetches.clone();
                tokio::spawn(async move {
                    let stream_handler = RecvDataStream::new(stream, pending_fetches_clone);
                    let mut handler = &stream_handler;
                    let mut count_in_this_stream: u64 = 0;

                    loop {
                        let (next_handler, object) = handler.next_object().await;
                        match object {
                            Some(_obj) => {
                                count_in_this_stream += 1;
                                handler = next_handler;
                            }
                            None => {
                                info!(
                                    "[Guard-Drain] uni-stream closed after {} objects",
                                    count_in_this_stream
                                );
                                break;
                            }
                        }
                    }
                });
            }
            Err(e) => {
                error!("[Guard] accept_uni 發生錯誤，連線可能已結束: {:?}", e);
                break;
            }
        }

        if last_log_time.elapsed() > Duration::from_secs(10) {
            info!(
                "[Guard] 仍然存活，保留 {} 條訂閱 stream，持續消費資料中...",
                kept_streams.len()
            );
            last_log_time = Instant::now();
        }
    }

    warn!("[Guard] connection 已結束，哨兵退出");
    Ok(())
}
