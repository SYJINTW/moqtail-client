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
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::sync::{RwLock, Mutex as TokioMutex, watch};
use tracing::{debug, error, info, warn};

// [YC] add
use ply_rs::parser::Parser;
use ply_rs::ply::{Property, PropertyAccess};
use std::fs::File;
use std::io::{BufReader, Write};
use std::time::{Duration, Instant};
use std::thread;
use serde::Deserialize;
use std::collections::{HashMap, VecDeque};
use std::io::Cursor;
use tokio::sync::mpsc as tokio_mpsc;
use std::sync::mpsc as std_mpsc;
use serde_json;

// Scheduler
use crate::scheduler::my_custom_scheduler;
use crate::camera_math::view_matrix_to_quat;
use crate::viewport_predictor::ViewportSample;
use crate::network_predictor::NetworkSample;

use minifb::{Key, Window, WindowOptions}; // For player

use crate::mesh_renderer::MeshRenderer;
use crate::models::{RasterizerConfig, RasterizerType};

// Decoder
use crate::decoders::{Decoder, DecoderRegistry};

// Fetch
use moqtail::model::common::location::Location;
use moqtail::model::control::fetch::{StandaloneFetchProps};
use moqtail::transport::data_stream_handler::FetchRequest;

// C++ FFI 函式宣告
unsafe extern "C" {
    // Original 3DGS
    fn orig_init_gpu_memory(max_points: usize, floats_per_point: usize);
    fn orig_update_gaussians_on_gpu(host_new_data: *const f32, new_points: usize, floats_per_point: usize);
    fn orig_render_dummy_frame(frame_index: i32, out_rgb_buffer: *mut u8, width: i32, height: i32);
    fn orig_render_frame_with_camera(
        frame_index: i32,
        out_rgb_buffer: *mut u8,
        width: i32,
        height: i32,
        view_matrix: *const f32,
        full_proj_matrix: *const f32,
        cam_pos: *const f32,
        tan_fovx: f32,
        tan_fovy: f32,
    );
    fn orig_free_gpu_memory();

    // LapisGS
    fn lapisgs_init_gpu_memory(max_points: usize, floats_per_point: usize);
    fn lapisgs_update_gaussians_on_gpu(host_new_data: *const f32, new_points: usize, floats_per_point: usize, resolution: f32);
    fn lapisgs_render_dummy_frame(frame_index: i32, out_rgb_buffer: *mut u8, width: i32, height: i32);
    fn lapisgs_render_frame_with_camera(
        frame_index: i32,
        out_rgb_buffer: *mut u8,
        width: i32,
        height: i32,
        view_matrix: *const f32,
        full_proj_matrix: *const f32,
        cam_pos: *const f32,
        tan_fovx: f32,
        tan_fovy: f32,
    );
    fn lapisgs_free_gpu_memory();

    // LMG
    fn lmg_init_gpu_memory(max_points: usize, floats_per_point: usize);
    fn lmg_update_gaussians_on_gpu(host_new_data: *const f32, new_points: usize, floats_per_point: usize, resolution: f32);
    fn lmg_render_frame_with_camera(
        frame_index: i32,
        out_rgb_buffer: *mut u8,
        mesh_rgb_in: *const u8,
        mesh_depth_in: *const f32,
        width: i32,
        height: i32,
        view_matrix: *const f32,
        full_proj_matrix: *const f32,
        cam_pos: *const f32,
        tan_fovx: f32,
        tan_fovy: f32,
    );
    fn lmg_free_gpu_memory();

}

// =========================================================
// Log
// =========================================================
#[derive(Debug, Clone, serde::Serialize)]
pub struct DownloadLogEntry {
    pub timestamp_ms: u128,      // wall clock (epoch ms)，方便對到其他系統的 log
    pub track_name: String,
    pub tile_id: String,
    pub layer_id: u32,
    pub relay_url: String,       // 你連線用的 relay 位址
    pub codec: String,               // 這個 layer 用的 codec
    pub subscribe_rtt_ms: f64,   // 送出 SUBSCRIBE -> 收到 SubscribeOk
    pub ttfb_ms: f64,            // SubscribeOk -> 收到第一個 object (Time to First Byte)
    pub download_ms: f64,        // 第一個 object -> 收完整份
    pub decode_ms: f64,              // 解碼耗時
    pub total_ms: f64,           // 從頭到尾
    pub compressed_bytes: usize,     // 壓縮後大小（原本的 size_bytes 改名更清楚）
    pub decompressed_bytes: usize,   // 解壓縮後大小
    pub throughput_mbps: f64,
    pub cache_hit_guess: bool,        // 用 TTFB 猜的，非權威，見下方說明
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct RenderLogEntry {
    pub trace_index: usize,
    pub expected_time_sec: f64,
    pub timestamp_ms: u128,
    pub render_ms: f64,
    pub upload_count: usize,
    pub upload_ms: f64,
}


fn print_render_summary(entries: &[RenderLogEntry], total_elapsed: Duration, target_fps: u32) {
    if entries.is_empty() {
        info!("[Render Summary] No frames were rendered, unable to generate analysis.");
        return;
    }

    let n = entries.len();
    let total_secs = total_elapsed.as_secs_f64();
    let actual_fps = n as f64 / total_secs;

    let render_times: Vec<f64> = entries.iter().map(|e| e.render_ms).collect();
    let upload_times: Vec<f64> = entries.iter().map(|e| e.upload_ms).collect();

    let mean = |v: &[f64]| -> f64 { v.iter().sum::<f64>() / v.len() as f64 };
    let max = |v: &[f64]| -> f64 { v.iter().cloned().fold(f64::MIN, f64::max) };
    let min = |v: &[f64]| -> f64 { v.iter().cloned().fold(f64::MAX, f64::min) };

    info!("========================================");
    info!("[Render Summary] Rendering Statistics Summary");
    info!("========================================");
    info!("Frames actually rendered: {}", n);
    info!("Total elapsed time: {:.2}s", total_secs);
    info!("Target FPS: {} | Actual rendered FPS: {:.2}", target_fps, actual_fps);
    info!("----------------------------------------");
    info!("Render time (ms)  — mean: {:.2} | max: {:.2} | min: {:.2}", mean(&render_times), max(&render_times), min(&render_times));
    info!("Upload time (ms)  — mean: {:.2} | max: {:.2}", mean(&upload_times), max(&upload_times));
    info!("========================================");
}

// =========================================================
// Render Thread 產出的最新畫面，Window/Save 各自 poll 取用
// =========================================================
pub struct FrameData {
    pub rgb: Vec<u8>,
    pub depth: Option<Vec<f32>>,
    pub trace_index: usize,
}

// =========================================================
// Network Worker -> Render Thread 之間傳遞的一塊場景資料
// 不同後端吃的資料形狀不一樣，用 enum 包起來走同一條通道
// =========================================================
pub enum SceneChunk {
    /// Mesh：頂點 (每點 3 個 f32)、頂點顏色 (每點 3 個 f32)、三角面片索引 (每面 3 個 i32)
    Mesh {
        tile_id: String,
        layer_id: u32,
        verts: Vec<f32>,
        colors: Vec<f32>,
        faces: Vec<i32>,
    },
    /// 3DGS / LapisGS：攤平成 num_points * floats_per_point 的 f32 陣列
    Gaussians {
        tile_id: String,
        layer_id: u32,
        buffer: Vec<f32>,
        num_points: usize,
        floats_per_point: usize,
        resolution: f32,
    },
}

// =========================================================
// 通用 gating 機制：任何 layer 若宣告了 dependency，
// 必須等被依賴的 layer 也「已上傳」才能放行；沒有 dependency 的 layer 永遠直接放行。
// =========================================================
/// 一個 pending 項目，可能是已經解析好的 chunk，也可能是還缺 base mesh、
/// 需要等 dependency 到位才能真正 derive 出來的 LMG enhancement layer。
enum PendingPayload {
    Ready(SceneChunk),
    NeedsMesh {
        metadata_bytes: Vec<u8>,
        resolution: f32,
    },
}

async fn check_pending(
    registry: &Arc<TokioMutex<TileRegistry>>,
    tx_data: &std_mpsc::Sender<SceneChunk>,
    tile_id: &str,
) {
    loop {
        // 找出這個 tile 裡，dependency 已經全部滿足的 pending layer
        let ready_key: Option<(String, u32)> = {
            let reg = registry.lock().await;
            reg.pending.iter().find_map(|((t, l), (_, deps))| {
                if t != tile_id {
                    return None;
                }
                let ok = deps.iter().all(|d| {
                    reg.uploaded_layers.get(&(t.clone(), *d)).copied().unwrap_or(false)
                });
                ok.then(|| (t.clone(), *l))
            })
        };

        let Some(key) = ready_key else { break };

        let (payload, _deps) = {
            let mut reg = registry.lock().await;
            reg.pending.remove(&key).expect("key just found under the same lock discipline")
        };

        if let Some(chunk) = resolve_payload(registry, &key.0, key.1, payload).await {
            {
                let mut reg = registry.lock().await;
                reg.uploaded_layers.insert(key.clone(), true);
            }
            let _ = tx_data.send(chunk);
            // 繼續 loop，看這次解鎖有沒有連鎖解鎖別的 layer
        }
    }
}

#[derive(Default)]
struct TileRegistry {
    /// (tile_id, layer_id) -> 是否已經上傳成功
    uploaded_layers: HashMap<(String, u32), bool>,
    /// 存住每個 tile 的 base mesh 原始 bytes，供該 tile 的 enhancement layer 之後使用
    base_mesh_bytes: HashMap<String, Vec<u8>>,  
    /// 還在等依賴的 layer，暫存的 chunk
    pending: HashMap<(String, u32), (PendingPayload, Vec<u32>)>,
}

impl TileRegistry {
    fn dependencies_ready(&self, tile_id: &str, dependency: &[u32]) -> bool {
        dependency.iter().all(|dep_layer_id| {
            self.uploaded_layers.get(&(tile_id.to_string(), *dep_layer_id)).copied().unwrap_or(false)
        })
    }

    fn mark_uploaded(&mut self, tile_id: &str, layer_id: u32) {
        self.uploaded_layers.insert((tile_id.to_string(), layer_id), true);
    }
}

// =========================================================
// 下載狀態表：給 Scheduler 查詢用，之後也是 dropping 決策的依據。
// 跟 TileRegistry 分開放——TileRegistry 只管 LMG dependency gating，
// 這張表管的是每個 (tile_id, layer_id) 目前的下載生命週期狀態。
// =========================================================
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerStatus {
    Requested,   // 已送出 SUBSCRIBE/FETCH，還沒開始收 bytes
    Downloading, // 已經開始收 bytes，還沒解析/derive 完成
    Ready,       // 已成功送進 render pipeline
    Failed,      // 下載、解碼、或解析失敗
}
/// (tile_id, layer_id) -> 目前狀態。Scheduler 跟 Network Engine 共用同一份。
pub type DownloadStatusMap = Arc<TokioMutex<HashMap<(String, u32), LayerStatus>>>;

// =========================================================
// Stream Dispatcher：整條 connection 只能有一個地方呼叫 accept_uni()，
// 因為這個 API 的語意是「連線上下一個被打開的 uni-stream，不管是誰的」，
// 多個 worker 各自呼叫會互搶彼此的 stream。這裡集中 accept，
// 讀出每個 stream 完整的 payload 之後，依 track_alias 查表轉交給對應的 worker。
// =========================================================
type StreamRoutes = Arc<TokioMutex<HashMap<u64, tokio_mpsc::UnboundedSender<Vec<u8>>>>>;

/// 註冊一個 track_alias 的接收路由，回傳的 receiver 會在對應的 uni-stream
/// 收完整份 payload 後收到一筆訊息。呼叫端負責在用完之後呼叫時自行從
/// StreamRoutes 移除，避免路由表無限增長。
async fn register_route(
    routes: &StreamRoutes,
    alias: u64,
) -> tokio_mpsc::UnboundedReceiver<Vec<u8>> {
    let (tx, rx) = tokio_mpsc::unbounded_channel();
    let mut map = routes.lock().await;
    map.insert(alias, tx);
    rx
}

/// 啟動唯一的 dispatcher task：持續 accept_uni()，讀完每個 stream 的
/// 完整 payload 後，依 object 帶的 track_alias 查路由表轉交出去。
/// 沒有註冊路由的 track_alias（例如已經被移除、或從未註冊）就丟棄並警告。
fn spawn_stream_dispatcher(connection: Arc<TransportConnection>, routes: StreamRoutes) {
    tokio::spawn(async move {
        let pending_fetches = Arc::new(RwLock::new(BTreeMap::new()));
        loop {
            let stream = match connection.accept_uni().await {
                Ok(s) => s,
                Err(e) => {
                    info!("[Dispatcher] accept_uni 結束: {:?}", e);
                    break;
                }
            };
            let routes_clone = routes.clone();
            let pending_fetches_clone = pending_fetches.clone();
            tokio::spawn(async move {
                let stream_handler = RecvDataStream::new(stream, pending_fetches_clone);
                let mut handler = &stream_handler;
                let mut full_payload = Vec::new();
                let mut alias: Option<u64> = None;

                loop {
                    let (next_handler, object) = handler.next_object().await;
                    match object {
                        Some(obj) => {
                            alias = Some(obj.track_alias);
                            let chunk = obj.payload.unwrap_or_default().to_vec();
                            full_payload.extend_from_slice(&chunk);
                            handler = next_handler;
                        }
                        None => break,
                    }
                }

                let Some(alias) = alias else {
                    // 空 stream，沒有任何 object，沒有 track_alias 可查，直接丟棄。
                    return;
                };
                let sender = {
                    let map = routes_clone.lock().await;
                    map.get(&alias).cloned()
                };
                match sender {
                    Some(tx) => {
                        let _ = tx.send(full_payload);
                    }
                    None => {
                        warn!(
                            "[Dispatcher] track_alias={} 沒有註冊路由，丟棄 {} bytes",
                            alias, full_payload.len()
                        );
                    }
                }
            });
        }
    });
}

// =========================================================
// 統一的渲染器介面 (Trait)
// =========================================================
pub trait RendererBackend: Send + Sync {
    fn init(&mut self, max_points: usize, floats_per_point: usize);
    /// 把新收到的一塊場景資料上傳到 GPU
    fn upload(&mut self, chunk: SceneChunk);
    fn render(
        &self, 
        // Rendering views
        frame_index: i32, rgb_out: &mut [u8], depth_out: Option<&mut [f32]>, width: i32, height: i32,
        // User traces
        view_matrix: &[f32; 16], full_proj_matrix: &[f32; 16], cam_pos: &[f32; 3],
        tan_fovx: f32, tan_fovy: f32
    );
    fn free(&mut self);
    /// 這個後端的 render() 會不會填 depth_out (目前只有 Mesh 會)
    fn produces_depth(&self) -> bool { false }
}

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

/// 3DGS 家族共用：收到 Mesh 資料代表 Metadata 的 rasterizer 與 layer format 對不起來
fn warn_unexpected_chunk(backend: &str, chunk: &SceneChunk) {
    if let SceneChunk::Mesh { .. } = chunk {
        error!("[Render] {} 後端收到 Mesh 資料，請檢查 Metadata 的 rasterizer.backend 與 layer.format 是否一致。", backend);
    }
}

// =========================================================
// 實作 Original 3DGS 包裝
// =========================================================
pub struct OriginalRasterizer;
impl RendererBackend for OriginalRasterizer {
    fn init(&mut self, max_points: usize, floats_per_point: usize) {
        unsafe { orig_init_gpu_memory(max_points, floats_per_point); }
    }
    fn upload(&mut self, chunk: SceneChunk) {
        match chunk {
            SceneChunk::Gaussians { buffer, num_points, floats_per_point, .. } => {
                unsafe { orig_update_gaussians_on_gpu(buffer.as_ptr(), num_points, floats_per_point); }
            }
            other => warn_unexpected_chunk("Original 3DGS", &other),
        }
    }
    fn render(&self, frame_index: i32, rgb_out: &mut [u8], _depth_out: Option<&mut [f32]>, width: i32, height: i32, view_matrix: &[f32; 16], full_proj_matrix: &[f32; 16], cam_pos: &[f32; 3], tan_fovx: f32, tan_fovy: f32) {
        unsafe { orig_render_frame_with_camera(frame_index, rgb_out.as_mut_ptr(), width, height, view_matrix.as_ptr(), full_proj_matrix.as_ptr(), cam_pos.as_ptr(), tan_fovx, tan_fovy); }
    }
    fn free(&mut self) { unsafe { orig_free_gpu_memory(); } }
}

// =========================================================
// 實作 LapisGS 包裝
// =========================================================
pub struct LapisRasterizer;
impl RendererBackend for LapisRasterizer {
    fn init(&mut self, max_points: usize, floats_per_point: usize) {
        unsafe { lapisgs_init_gpu_memory(max_points, floats_per_point); }
    }
    fn upload(&mut self, chunk: SceneChunk) {
        match chunk {
            SceneChunk::Gaussians { buffer, num_points, floats_per_point, resolution, .. } => {
                unsafe { lapisgs_update_gaussians_on_gpu(buffer.as_ptr(), num_points, floats_per_point, resolution); }
            }
            other => warn_unexpected_chunk("LapisGS", &other),
        }
    }
    fn render(&self, frame_index: i32, rgb_out: &mut [u8], _depth_out: Option<&mut [f32]>,width: i32, height: i32, view_matrix: &[f32; 16], full_proj_matrix: &[f32; 16], cam_pos: &[f32; 3], tan_fovx: f32, tan_fovy: f32) {
        unsafe { lapisgs_render_frame_with_camera(frame_index, rgb_out.as_mut_ptr(), width, height, view_matrix.as_ptr(), full_proj_matrix.as_ptr(), cam_pos.as_ptr(), tan_fovx, tan_fovy); }
    }
    fn free(&mut self) { unsafe { lapisgs_free_gpu_memory(); } }
}

// =========================================================
// 實作 Mesh 包裝 (純 Rust wgpu，不經過 CUDA FFI)
// =========================================================
pub struct MeshRasterizer {
    renderer: MeshRenderer,
}

impl MeshRasterizer {
    pub fn new(width: u32, height: u32) -> Result<Self> {
        let renderer = pollster::block_on(MeshRenderer::new(width, height))
            .map_err(|e| anyhow::anyhow!("初始化 Mesh (wgpu) 渲染器失敗: {}", e))?;
        Ok(Self { renderer })
    }
}

impl RendererBackend for MeshRasterizer {
    fn init(&mut self, _max_points: usize, _floats_per_point: usize) {
        // wgpu 的 buffer 是在 upload() 收到實際頂點數時才配置，不需要預先挖 VRAM
    }
    fn upload(&mut self, chunk: SceneChunk) {
        match chunk {
            SceneChunk::Mesh { verts, colors, faces, .. } => {
                self.renderer.add_mesh(&verts, &colors, &faces);
            }
            SceneChunk::Gaussians { .. } => {
                error!("[Render] Mesh 後端收到 3DGS 點雲資料，請檢查 Metadata 的 rasterizer.backend 與 layer.format 是否一致。");
            }
        }
    }
    fn render(&self, _frame_index: i32, rgb_out: &mut [u8], depth_out: Option<&mut [f32]>, _width: i32, _height: i32, _view_matrix: &[f32; 16], full_proj_matrix: &[f32; 16], _cam_pos: &[f32; 3], _tan_fovx: f32, _tan_fovy: f32) {
        // full_proj_matrix 已經是 view * proj，直接當成 shader 的 view_proj 使用
        self.renderer.render_into(full_proj_matrix, rgb_out, depth_out);
    }
    fn free(&mut self) {
        // wgpu 的資源會隨著 MeshRenderer 被 drop 自動釋放
    }
    fn produces_depth(&self) -> bool { true }
}

// =========================================================
// 實作 LMG 包裝
// =========================================================
pub struct LmgRasterizer {
    mesh_renderer: MeshRenderer,
}

impl LmgRasterizer {
    pub fn new(width: u32, height: u32) -> Result<Self> {
        let renderer = pollster::block_on(MeshRenderer::new(width, height))
            .map_err(|e| anyhow::anyhow!("初始化 LMG Mesh (wgpu) 渲染器失敗: {}", e))?;
        Ok(Self { mesh_renderer: renderer })
    }
}

impl RendererBackend for LmgRasterizer {
    fn init(&mut self, max_points: usize, floats_per_point: usize) {
        unsafe { lmg_init_gpu_memory(max_points, floats_per_point); }
    }

    fn upload(&mut self, chunk: SceneChunk) {
        match chunk {
            SceneChunk::Mesh { verts, colors, faces, .. } => {
                self.mesh_renderer.add_mesh(&verts, &colors, &faces);
            }
            SceneChunk::Gaussians { buffer, num_points, floats_per_point, resolution, .. } => {
                unsafe {
                    lmg_update_gaussians_on_gpu(buffer.as_ptr(), num_points, floats_per_point, resolution);
                }
            }
        }
    }

    fn render(&self, frame_index: i32, rgb_out: &mut [u8], _depth_out: Option<&mut [f32]>, width: i32, height: i32, view_matrix: &[f32;16], full_proj_matrix: &[f32;16], cam_pos: &[f32;3], tan_fovx: f32, tan_fovy: f32) {
        // 第一階段：渲染 mesh，拿到 RGB + depth（CPU 端暫存，作為 LMG 的背景輸入）
        // eprintln!("[LMG DEBUG] before mesh render_into, width={} height={}", width, height);
        let mut mesh_rgb = vec![0u8; (width * height * 3) as usize];
        let mut mesh_depth = vec![0f32; (width * height) as usize];
        self.mesh_renderer.render_into(full_proj_matrix, &mut mesh_rgb, Some(&mut mesh_depth));
        // eprintln!("[LMG DEBUG] after mesh render_into, mesh_rgb.len()={}", mesh_rgb.len());

        // 第二階段：把 mesh 的 RGB+depth 傳進 LMG，疊加渲染 Gaussian
        unsafe {
            // eprintln!("[LMG DEBUG] before lmg_render_frame_with_camera");
            lmg_render_frame_with_camera(
                frame_index,
                rgb_out.as_mut_ptr(),
                mesh_rgb.as_ptr(),
                mesh_depth.as_ptr(),
                width, height,
                view_matrix.as_ptr(), full_proj_matrix.as_ptr(), cam_pos.as_ptr(),
                tan_fovx, tan_fovy,
            );
            // eprintln!("[LMG DEBUG] after lmg_render_frame_with_camera");
        }
    }

    fn free(&mut self) { unsafe { lmg_free_gpu_memory(); } }

    fn produces_depth(&self) -> bool { false }
}

// =========================================================
// Metadata Parser
// =========================================================
#[derive(Deserialize, Debug, Clone)]
pub struct SceneMetadata {
    pub scene_id: String,
    pub version: String,
    pub rasterizer: RasterizerConfig,
    pub global_bounding_box: BoundingBox,
    pub total_tiles: usize,
    pub tiles: Vec<TileInfo>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct BoundingBox {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

#[derive(Deserialize, Debug, Clone)]
pub struct TileInfo {
    pub tile_id: String,           
    pub bounding_box: BoundingBox, 
    pub layers: Vec<LayerInfo>,
}

// 新增這個 Enum 來嚴格定義支援的 3D 格式
#[derive(Deserialize, Debug, Clone, PartialEq)]
pub enum LayerFormat {
    PointCloud,
    Mesh,
    Gaussian,
    LMGMesh,
    LMGGaussian,
    LAPISGS
}

#[derive(Deserialize, Debug, Clone)]
pub struct LayerInfo {
    pub layer_id: u32,
    pub track_name: String,       // MOQ 實際訂閱用的 Track 名稱
    pub format: LayerFormat,
    // #[serde(default = "default_codec")]
    pub codec: String,            // 資料在線上的「壓縮方式」：例如 "raw", "draco", "gzip", "my_custom_codec"
    pub dependency: Vec<u32>,     // 依賴的層級
    pub num_points: usize,        // 點雲數量 (預先分配 GPU 記憶體用)
    pub size_bytes: usize,        // 檔案大小 (Scheduler 計算頻寬用)
    pub resolutions: f32,         // 通常用 float，這裡直接宣告為 f32 方便轉換
}

// fn default_codec() -> String { "raw".to_string() }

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
    // 標準 Mesh 的頂點顏色 (red/green/blue)，負值代表這個 PLY 沒有這些屬性
    r: f32, g: f32, b: f32,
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
            r: -1.0, g: -1.0, b: -1.0,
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
        match property {
            // PLY 檔案裡的屬性通常是 f32 (在 ply-rs 裡稱為 Float)
            Property::Float(v) => match key.as_str() {
                "x" => self.x = v,
                "y" => self.y = v,
                "z" => self.z = v,
                "f_dc_0" => self.f_dc_0 = v,
                "f_dc_1" => self.f_dc_1 = v,
                "f_dc_2" => self.f_dc_2 = v,
                // 有些 Mesh 會把顏色存成 0~255 的 float
                "red" => self.r = v / 255.0,
                "green" => self.g = v / 255.0,
                "blue" => self.b = v / 255.0,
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
            },
            // 標準 Mesh 的顏色通常是 uchar (0~255)
            Property::UChar(v) => match key.as_str() {
                "red" => self.r = v as f32 / 255.0,
                "green" => self.g = v as f32 / 255.0,
                "blue" => self.b = v as f32 / 255.0,
                _ => {}
            },
            _ => {}
        }
    }
}


// =========================================================
// Mesh
// =========================================================
#[derive(Debug, Default)]
struct MeshFace {
    vertex_indices: Vec<i32>,
}

impl PropertyAccess for MeshFace {
    fn new() -> Self {
        MeshFace::default()
    }
    fn set_property(&mut self, key: String, property: Property) {
        if key == "vertex_indices" || key == "vertex_index" {
            if let Property::ListInt(indices) = property {
                self.vertex_indices = indices;
            }
        }
    }
}

/// 3DGS 球諧函數 (SH) 的直流分量常數，用來把 f_dc 轉回一般 RGB
const SH_C0: f32 = 0.28209479177387814;

fn parse_mesh_ply_from_memory(payload: &[u8]) -> Option<(Vec<f32>, Vec<f32>, Vec<i32>)> {
    let mut cursor = std::io::Cursor::new(payload);
    
    // 建立一個能同時解析 GaussianPoint 和 MeshFace 的 Parser
    let p = ply_rs::parser::Parser::<GaussianPoint>::new();
    let face_parser = ply_rs::parser::Parser::<MeshFace>::new();
    
    let ply = p.read_ply(&mut cursor).ok()?;
    
    let mut verts = Vec::new();
    let mut colors = Vec::new();
    let mut faces = Vec::new();

    // 1. 讀取頂點與顏色
    if let Some(vertices) = ply.payload.get("vertex") {
        for point in vertices {
            verts.push(point.x);
            verts.push(point.y);
            verts.push(point.z);
            
            if point.r >= 0.0 {
                // 情況 A：標準 Mesh，直接讀到了 red/green/blue
                colors.push(point.r);
                colors.push(point.g);
                colors.push(point.b);
            } else {
                // 情況 B：3DGS 產生的 Mesh，只有 f_dc_*，需要從 SH 轉回 RGB
                colors.push((point.f_dc_0 * SH_C0 + 0.5).clamp(0.0, 1.0));
                colors.push((point.f_dc_1 * SH_C0 + 0.5).clamp(0.0, 1.0));
                colors.push((point.f_dc_2 * SH_C0 + 0.5).clamp(0.0, 1.0));
            }
        }
    }

    // 2. 讀取三角形面片 (Faces)
    // 注意：讀取 face 時需要重新 parse，因為 ply-rs 需要針對不同的 element 使用不同的 Parser
    let mut cursor_face = std::io::Cursor::new(payload);
    if let Ok(ply_faces) = face_parser.read_ply(&mut cursor_face) {
        if let Some(face_elements) = ply_faces.payload.get("face") {
            for face in face_elements {
                // 確保它是三角形 (3個頂點)
                if face.vertex_indices.len() == 3 {
                    faces.push(face.vertex_indices[0]);
                    faces.push(face.vertex_indices[1]);
                    faces.push(face.vertex_indices[2]);
                }
            }
        }
    }

    if verts.is_empty() || faces.is_empty() {
        return None;
    }

    Some((verts, colors, faces))
}

/// 把線性深度 (w_clip) 正規化成 8-bit 灰階預覽圖。背景 (BACKGROUND_DEPTH) 一律畫成純黑。
fn save_depth_preview(output_dir: &str, frame_index: usize, depth: &[f32], width: usize, height: usize) {
    let (mut near, mut far) = (f32::MAX, f32::MIN);
    for &d in depth.iter().filter(|d| **d > 0.0 && d.is_finite()) {
        near = near.min(d);
        far = far.max(d);
    }
    let span = if far > near { far - near } else { 1.0 };

    let preview: Vec<u8> = depth
        .iter()
        .map(|&d| {
            if d <= 0.0 || !d.is_finite() {
                0 // 背景
            } else {
                // 越近越亮，方便肉眼判斷前後關係
                (255.0 * (1.0 - (d - near) / span)).clamp(1.0, 255.0) as u8
            }
        })
        .collect();

    let file_name = format!("{}/depth_{:04}.png", output_dir, frame_index);
    if let Err(e) = image::save_buffer(&file_name, &preview, width as u32, height as u32, image::ColorType::L8) {
        error!("[Save Worker] 寫入 {} 失敗: {:?}", file_name, e);
    }
}

// =========================================================
// User Traces
// =========================================================

// 定義符合 JSON 結構的資料型態
#[derive(Deserialize, Debug)]
pub struct NeRfDatasetJson {
    pub camera_angle_x: f32,
    pub frames: Vec<NeRfFrameJson>,
}

#[derive(Deserialize, Debug)]
pub struct NeRfFrameJson {
    pub file_path: String,
    pub transform_matrix: [[f32; 4]; 4],
}

// 每一幀的攝影機視角參數
#[derive(Clone, Debug)]
pub struct FrameTrace {
    pub cam_pos: [f32; 3],
    pub view_matrix: [f32; 16],
    pub full_proj_matrix: [f32; 16],
    pub tan_fovx: f32,
    pub tan_fovy: f32,
}

// For parsing NeRF format to 3DGS rasterizer
// 4x4 矩陣相乘輔助函式 (Row-major 扁平陣列乘法)
fn mat4_multiply(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
    let mut out = [0.0; 16];
    for r in 0..4 {
        for c in 0..4 {
            let mut sum = 0.0;
            for k in 0..4 {
                sum += a[r * 4 + k] * b[k * 4 + c];
            }
            out[r * 4 + c] = sum;
        }
    }
    out
}

// 根據 Inria 3DGS 官方標準建立 Projection Matrix
fn get_projection_matrix(znear: f32, zfar: f32, tan_fovx: f32, tan_fovy: f32) -> [f32; 16] {
    let mut p = [0.0; 16];
    // Inria 3DGS 格式 (Column-major in CUDA / Transposed in PyTorch)
    p[0] = 1.0 / tan_fovx;
    p[5] = 1.0 / tan_fovy;
    p[10] = zfar / (zfar - znear);
    p[11] = 1.0;
    p[14] = -(zfar * znear) / (zfar - znear);
    p
}

// 從 JSON 檔案載入並轉換所有 Frames
pub fn load_traces_from_nerf_json(json_path: &str) -> Result<Vec<FrameTrace>, Box<dyn std::error::Error>> {
    let file = File::open(json_path)?;
    let reader = BufReader::new(file);
    let dataset: NeRfDatasetJson = serde_json::from_reader(reader)?;

    let fovx = dataset.camera_angle_x;
    let tan_fovx = (fovx * 0.5).tan();
    let tan_fovy = tan_fovx; // NeRF Synthetic 預設為正方形 (800x800)

    let znear = 0.2f32;
    let zfar = 100.0f32;
    let proj_mat = get_projection_matrix(znear, zfar, tan_fovx, tan_fovy);

    let mut traces = Vec::new();

    for frame in dataset.frames {
        let c2w = frame.transform_matrix;

        // 1. 取得相機世界座標位置 cam_pos (c2w 的平移部分)
        let cam_pos = [c2w[0][3], c2w[1][3], c2w[2][3]];

        // 2. 將 Blender 座標系轉為 COLMAP/3DGS 座標系 (將 Y 與 Z 軸方向反轉)
        let r_c2w = [
            [ c2w[0][0], -c2w[0][1], -c2w[0][2] ],
            [ c2w[1][0], -c2w[1][1], -c2w[1][2] ],
            [ c2w[2][0], -c2w[2][1], -c2w[2][2] ],
        ];

        // 3. 計算 World-to-Camera (w2c)
        // 旋轉部分為正交矩陣的轉置 (R_w2c = R_c2w^T)
        let r_w2c = [
            [ r_c2w[0][0], r_c2w[1][0], r_c2w[2][0] ],
            [ r_c2w[0][1], r_c2w[1][1], r_c2w[2][1] ],
            [ r_c2w[0][2], r_c2w[1][2], r_c2w[2][2] ],
        ];

        // 平移部分: t_w2c = - R_w2c * cam_pos
        let t_w2c = [
            -(r_w2c[0][0] * cam_pos[0] + r_w2c[0][1] * cam_pos[1] + r_w2c[0][2] * cam_pos[2]),
            -(r_w2c[1][0] * cam_pos[0] + r_w2c[1][1] * cam_pos[1] + r_w2c[1][2] * cam_pos[2]),
            -(r_w2c[2][0] * cam_pos[0] + r_w2c[2][1] * cam_pos[1] + r_w2c[2][2] * cam_pos[2]),
        ];

        // 4. 組裝 view_matrix (16 floats，依 3DGS 內部記憶體格式存放)
        let view_matrix: [f32; 16] = [
            r_w2c[0][0], r_w2c[1][0], r_w2c[2][0], 0.0,
            r_w2c[0][1], r_w2c[1][1], r_w2c[2][1], 0.0,
            r_w2c[0][2], r_w2c[1][2], r_w2c[2][2], 0.0,
            t_w2c[0],    t_w2c[1],    t_w2c[2],    1.0,
        ];

        // 5. 計算 full_proj_matrix = view_matrix * proj_mat
        let full_proj_matrix = mat4_multiply(&view_matrix, &proj_mat);

        traces.push(FrameTrace {
            cam_pos,
            view_matrix,
            full_proj_matrix,
            tan_fovx,
            tan_fovy,
        });
    }

    Ok(traces)
}

// =========================================================
// 新增這個函式，直接吃記憶體裡的二進位資料
// =========================================================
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

/// 依 Metadata 宣告的 layer 格式挑選對應的 PLY 解析器
fn parse_layer_payload(payload: &[u8], format: &LayerFormat, resolution: f32, tile_id: String, layer_id: u32) -> Option<SceneChunk> {
    match format {
        LayerFormat::Mesh | LayerFormat::LMGMesh => {
            let (verts, colors, faces) = parse_mesh_ply_from_memory(payload)?;
            Some(SceneChunk::Mesh { tile_id, layer_id, verts, colors, faces })
        }
        LayerFormat::Gaussian | LayerFormat::LAPISGS | LayerFormat::PointCloud => {
            let (buffer, num_points, floats_per_point) = parse_ply_from_memory(payload)?;
            Some(SceneChunk::Gaussians { tile_id, layer_id, buffer, num_points, floats_per_point, resolution })
        }
        LayerFormat::LMGGaussian => None,
    }
}

/// 把已下載的 base mesh bytes + LMG enhancement metadata bytes，
/// 合成出一份完整的 3DGS SceneChunk::Gaussians。
fn derive_lmg_gaussians(
    mesh_bytes: &[u8],
    metadata_bytes: &[u8],
    tile_id: String,
    layer_id: u32,
    resolution: f32,
) -> Option<SceneChunk> {
    let mesh = lmg_format::ply::parse_mesh_bytes(mesh_bytes)
        .map_err(|e| error!("[LMG] tile={} mesh 解析失敗: {}", tile_id, e))
        .ok()?;

    let bundle = lmg_format::Bundle::from_bytes(metadata_bytes)
        .map_err(|e| error!("[LMG] tile={} bundle 解析失敗: {}", tile_id, e))
        .ok()?;

    let derived = bundle
        .derive_with_mesh(&mesh)
        .map_err(|e| error!("[LMG] tile={} derive 失敗: {}", tile_id, e))
        .ok()?;

    let num_points = derived.xyz.len();
    if num_points == 0 {
        warn!("[LMG] tile={} derive 出 0 個點", tile_id);
        return None;
    }
    let n_rest = bundle.f_rest.len() / num_points;
    let floats_per_point = 3 + 3 + n_rest + 1 + 3 + 4;

    let mut buffer = Vec::with_capacity(num_points * floats_per_point);
    for i in 0..num_points {
        buffer.extend_from_slice(&derived.xyz[i]);
        buffer.extend_from_slice(&bundle.f_dc[i * 3..i * 3 + 3]);
        buffer.extend_from_slice(&bundle.f_rest[i * n_rest..(i + 1) * n_rest]);
        buffer.push(bundle.opacity[i]);
        buffer.extend_from_slice(&derived.scaling[i]);
        buffer.extend_from_slice(&derived.rotation[i]);
    }

    Some(SceneChunk::Gaussians {
        tile_id,
        layer_id,
        buffer,
        num_points,
        floats_per_point,
        resolution,
    })
}

/// 依 dependency 判斷是否放行；不放行就暫存，放行後順便檢查有沒有其他 pending 也跟著解鎖。
async fn send_or_defer(
    registry: &Arc<TokioMutex<TileRegistry>>,
    tx_data: &std_mpsc::Sender<SceneChunk>,
    tile_id: String,
    layer_id: u32,
    dependency: Vec<u32>,
    payload: PendingPayload,
) {
    let mut reg = registry.lock().await;

    let ready = dependency
        .iter()
        .all(|dep| reg.uploaded_layers.get(&(tile_id.clone(), *dep)).copied().unwrap_or(false));

    if ready {
        drop(reg); // 先釋放鎖，避免 resolve 過程中持鎖太久
        if let Some(chunk) = resolve_payload(registry, &tile_id, layer_id, payload).await {
            reg = registry.lock().await;
            reg.uploaded_layers.insert((tile_id.clone(), layer_id), true);
            drop(reg);
            let _ = tx_data.send(chunk);
            check_pending(registry, tx_data, &tile_id).await;
        }
    } else {
        reg.pending.insert((tile_id.clone(), layer_id), (payload, dependency));
    }
}

/// 把 PendingPayload 真正轉成 SceneChunk：Ready 直接回傳，
/// NeedsMesh 則去查 base_mesh_bytes，呼叫 derive_lmg_gaussians。
async fn resolve_payload(
    registry: &Arc<TokioMutex<TileRegistry>>,
    tile_id: &str,
    layer_id: u32,
    payload: PendingPayload,
) -> Option<SceneChunk> {
    match payload {
        PendingPayload::Ready(chunk) => Some(chunk),
        PendingPayload::NeedsMesh { metadata_bytes, resolution } => {
            let mesh_bytes = {
                let reg = registry.lock().await;
                reg.base_mesh_bytes.get(tile_id).cloned()
            };
            match mesh_bytes {
                Some(mesh_bytes) => {
                    // layer_id 這裡先傳 0 佔位，實際呼叫處會在下方 check_pending 補正確值
                    derive_lmg_gaussians(&mesh_bytes, &metadata_bytes, tile_id.to_string(), layer_id, resolution)
                }
                None => {
                    error!("[LMG] tile={} 缺少 base mesh bytes，無法 derive enhancement layer", tile_id);
                    None
                }
            }
        }
    }
}

// =========================================================
// STREAMING
// =========================================================
#[derive(Debug)]
pub enum NetworkCommand {
    Subscribe {
        track_name: String,
        priority: u8,
        resolution: f32,
        /// Metadata 裡宣告的 layer 格式，決定下載完要用哪個 PLY 解析器
        format: LayerFormat,
    },
    Drop {
        track_name: String,
    },
    // 如果你的 MOQ API 支援動態改 Priority，可以加這個
    UpdatePriority {
        track_name: String, 
        priority: u8
    },
}

/// 輔助函式：等待並接收一個特定 track_alias 的完整檔案 (Multiple Chunks)
async fn receive_single_file(
    connection: &Arc<TransportConnection>,
    expected_alias: u64,
) -> Result<(Vec<u8>, Instant)> {
    let pending_fetches = Arc::new(RwLock::new(BTreeMap::new()));
    let mut first_byte_at: Option<Instant> = None;

    info!("[Client] 等待 Publisher 開啟資料通道 (期待 track_alias={})...", expected_alias);
    loop {
        let stream = connection.accept_uni().await?;
        info!("[Client] Publisher 已開啟資料通道，準備接收資料...");
        
        let stream_handler = RecvDataStream::new(stream, pending_fetches.clone());
        let mut handler = &stream_handler; // 注意這裡必須加 mut
        
        // 用來存放把所有小塊拼起來的完整檔案
        let mut full_payload = Vec::new();
        
        loop {
            // 讀取這條流裡面的下一個 Object
            let (next_handler, object) = handler.next_object().await;
            match object {
                Some(obj) => {
                    if first_byte_at.is_none() {
                        first_byte_at = Some(Instant::now()); // ttfb
                    }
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
                    info!("[Client] 資料通道關閉，接收完畢！");
                    if !full_payload.is_empty() {
                        return Ok((full_payload, first_byte_at.unwrap_or_else(Instant::now)));
                    } else {
                        // 如果這個通道是空的，就跳出內層迴圈，繼續等下一個通道
                        break;
                    }
                }
            }
        }
    }
}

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

/// Fetch one track's full data via a standalone FETCH on its own bidirectional
/// request stream, then read the response's uni-stream(s) until closed.
/// Returns the concatenated payload bytes.
async fn fetch_track(
    connection: &Arc<TransportConnection>,
    namespace: &str,
    track_name: &str,
    request_id: u64,
) -> Result<(Vec<u8>, Instant)> {
    let ns = Tuple::from_utf8_path(namespace);
    info!(
        "Fetching track: {}/{} (request_id={})",
        namespace, track_name, request_id
    );

    let standalone_fetch_props = StandaloneFetchProps {
        track_namespace: ns,
        track_name: TupleField::from_utf8(track_name),
        start_location: Location::new(0, 0),
        end_location: Location::new(0, 0), // object=0 -> relay 視為「整個 group」，clamp 到實際 largest object
    };

    let parameters = vec![MessageParameter::new_subscriber_priority(200)];
    let fetch = Fetch::new_standalone(request_id, standalone_fetch_props, parameters);

    let (send, recv) = connection.open_bi().await?;
    let mut request_stream = ControlStreamHandler::new(send, recv);
    request_stream
        .send(&ControlMessage::Fetch(Box::new(fetch.clone())))
        .await
        .map_err(|e| anyhow::anyhow!("Failed to send FETCH: {:?}", e))?;

    // 每個 fetch task 各自維護自己的 pending_fetches，只放自己這一筆 request，
    // 避免跟其他 track 的 fetch 互相干擾。
    let pending_fetches = Arc::new(RwLock::new(BTreeMap::new()));
    pending_fetches
        .write()
        .await
        .insert(request_id, FetchRequest::new(request_id, 1, fetch, 0));

    match request_stream.next_message().await {
        Ok(ControlMessage::FetchOk(m)) => {
            info!(
                "FETCH accepted for track={}: end_location={:?}",
                track_name, m.end_location
            );
        }
        Ok(ControlMessage::RequestError(m)) => {
            anyhow::bail!("FETCH rejected for {}: {:?}", track_name, m);
        }
        Ok(m) => anyhow::bail!("Expected FetchOk for {}, got {:?}", track_name, m),
        Err(e) => anyhow::bail!("Failed waiting for FetchOk for {}: {:?}", track_name, e),
    }

    // 拿到 FetchOk 之後，這條 request stream 沒有其他用途了，但要保留住直到
    // 資料收完 —— 這跟 SUBSCRIBE 那邊的 `stream` 要保留住是同樣的道理，
    // 讓 relay 知道這個 fetch 還「活著」。等收完資料再讓它自然被 drop。
    let mut first_byte_at: Option<Instant> = None;
    let mut full_payload = Vec::new();

    info!("[Client] 等待 Publisher/Relay 開啟 FETCH 資料通道 (track={})...", track_name);
    'outer: loop {
        let stream = connection.accept_uni().await?;
        let stream_handler = RecvDataStream::new(stream, pending_fetches.clone());
        let mut handler = &stream_handler;

        loop {
            let (next_handler, object) = handler.next_object().await;
            match object {
                Some(obj) => {
                    if first_byte_at.is_none() {
                        first_byte_at = Some(Instant::now());
                    }
                    let chunk = obj.payload.unwrap_or_default().to_vec();
                    full_payload.extend_from_slice(&chunk);
                    handler = next_handler;
                }
                None => {
                    info!("[Client] FETCH 資料通道關閉，track={} 接收完畢！", track_name);
                    break 'outer;
                }
            }
        }
    }

    drop(request_stream); // 收完資料，這時候才放掉 request stream

    if full_payload.is_empty() {
        anyhow::bail!("FETCH for {} returned no data", track_name);
    }

    Ok((full_payload, first_byte_at.unwrap_or_else(Instant::now)))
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
  pub use_fetch: bool // [YC] add: if the subscriber uses FETCH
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

// [YC]: Start from here: run() in subscriber.rs
pub async fn run(moq: MoqConnection, config: SubscribeConfig) -> Result<()> {
    info!("[YC] Start from here: run() in subscriber.rs");

    // =========================================================
    // Setup parameters
    // =========================================================
    
    // Scheduler parameters
    let window_size = 30;
    
    // Rendering
    let target_fps = 15; // [10, 15, 30, 60, 120] fps
    let width = 800;
    let height = 800;
    let max_total_points = 50_000_000; // 假設你整個場景疊加起來最多不會超過 5000 萬點
    // let max_total_points = 20_000_000; // 假設你整個場景疊加起來最多不會超過 2000 萬點
    let floats_per_point = 59;

    // User Traces
    // let trace_path = "/home/syjintw/Desktop/dataset/traces/trace1.json";
    // let trace_path = "/home/syjintw/Desktop/dataset/traces/trace2.json";
    // let trace_path = "/home/syjintw/Desktop/dataset/traces/transform_train.json";
    let trace_path = "/home/syjintw/Desktop/dataset/traces/transform_train_repeat5.json";
    
    let trace_list = load_traces_from_nerf_json(trace_path)
        .expect("無法解析 NeRF JSON 相機軌跡檔案！");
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
    spawn_stream_dispatcher(connection.clone(), stream_routes.clone());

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
        
        // 動態選擇渲染引擎！(工廠模式)
        let mut renderer: Box<dyn RendererBackend> = match rasterizer_type {
            RasterizerType::Gaussian => {
                info!("[Render] 偵測到 Original 3DGS 配置，初始化原版渲染引擎...");
                Box::new(OriginalRasterizer)
            },
            RasterizerType::LAPISGS => {
                info!("[Render] 偵測到 LapisGS 配置，初始化 Lapis 渲染引擎...");
                Box::new(LapisRasterizer)
            },
            RasterizerType::Mesh => {
                info!("[Render] 偵測到 Mesh 配置，初始化 wgpu 網格渲染引擎...");
                match MeshRasterizer::new(width as u32, height as u32) {
                    Ok(mesh) => Box::new(mesh),
                    Err(e) => {
                        error!("[Render] {:?}", e);
                        return;
                    }
                }
            },
            RasterizerType::LMG => {
                info!("[Render] 偵測到 LMG 配置，初始化 LMG 渲染引擎...");
                match LmgRasterizer::new(width as u32, height as u32) {
                    Ok(lmg) => Box::new(lmg),
                    Err(e) => {
                        error!("[Render] {:?}", e);
                        return;
                    }
                }
            },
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
                let tx_netstat_clone = tx_netstat.clone();
                let track_clone = track_name.clone();
                let tile_registry_clone = tile_registry.clone();
                let decoder_registry_clone = decoder_registry.clone();
                let download_status_clone = download_status.clone();
                let stream_routes_clone = stream_routes.clone();
                let relay_url = "unknown".to_string();
                let (tile_id, layer_id, dependency, codec) = track_meta.get(&track_name).cloned()
                    .unwrap_or(("unknown".into(), 0, vec![], "raw".into()));
                let order = config.group_order;
                let forward = config.forward;
                let use_fetch = config.use_fetch;
                
                {
                    let mut st = download_status.lock().await;
                    st.insert((tile_id.clone(), layer_id), LayerStatus::Requested);
                }

                // 派一個 Worker 去處理網路下載
                let handle = tokio::spawn(async move {
                    let t0 = Instant::now();
                    let wall_clock_ms = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH).unwrap().as_millis();
                    
                    let fetch_result: Result<(Vec<u8>, Instant, Instant)> = if use_fetch {
                        // ===== FETCH 路徑 =====
                        // 注意：fetch_track 內部仍自己呼叫 accept_uni()，如果多個 track
                        // 同時走 FETCH 路徑，會有跟 SUBSCRIBE 路徑修好之前一樣的 race
                        // condition。目前只先修 SUBSCRIBE 路徑；FETCH 路徑之後要並行使用時
                        // 需要比照這裡的做法，同樣走 dispatcher。
                        match fetch_track(&conn_clone, &ns, &track_clone, req_id).await {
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

                            let _ = tx_netstat_clone.send(NetworkSample {
                                timestamp_ms: wall_clock_ms as f64,
                                throughput_mbps,
                                rtt_ms: subscribe_rtt_ms,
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

