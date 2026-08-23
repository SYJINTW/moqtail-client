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

// Mesh rendering (wgpu)
use crate::mesh_renderer::MeshRenderer;

use minifb::{Key, Window, WindowOptions}; // For player

// C++ FFI 函式宣告
unsafe extern "C" {
    fn init_gpu_memory(max_points: usize, floats_per_point: usize);
    fn update_gaussians_on_gpu(host_new_data: *const f32, new_points: usize, floats_per_point: usize);
    fn render_dummy_frame(frame_index: i32, out_rgb_buffer: *mut u8, width: i32, height: i32);
    fn render_frame_with_camera(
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
    fn free_gpu_memory();
}

// =========================================================
// Metadata Parser
// =========================================================
#[derive(Deserialize, Debug, Clone)]
pub struct SceneMetadata {
    pub scene_id: String,
    pub version: String,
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

// 🌟 新增這個 Enum 來嚴格定義支援的 3D 格式
#[derive(Deserialize, Debug, Clone, PartialEq)]
pub enum LayerFormat {
    PointCloud,
    Mesh,
    Gaussian,
    LMGMesh,
    LMGGaussian
}

#[derive(Deserialize, Debug, Clone)]
pub struct LayerInfo {
    pub layer_id: u32,
    pub track_name: String,       // MOQ 實際訂閱用的 Track 名稱
    pub format: LayerFormat,
    pub dependency: Vec<u32>,     // 依賴的層級
    pub num_points: usize,        // 點雲數量 (預先分配 GPU 記憶體用)
    pub size_bytes: usize,        // 檔案大小 (Scheduler 計算頻寬用)
}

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
    r: f32, g: f32, b: f32, // 新增這三個，用來接標準 Mesh 的 RGB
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
            r: -1.0, g: -1.0, b: -1.0, // 初始化為 -1，代表「沒讀到標準顏色」
        }
    }
}

// 實作 ply-rs 的 PropertyAccess 特徵，告訴解析器如何把檔案裡的資料填進我們的 GaussianPoint
impl PropertyAccess for GaussianPoint {
    fn new() -> Self {
        GaussianPoint::default()
    }

    fn set_property(&mut self, key: String, property: Property) {
        match property {
            Property::Float(v) => {
                match key.as_str() {
                    "x" => self.x = v, "y" => self.y = v, "z" => self.z = v,
                    "f_dc_0" => self.f_dc_0 = v, "f_dc_1" => self.f_dc_1 = v, "f_dc_2" => self.f_dc_2 = v,
                    "red" => self.r = v / 255.0, "green" => self.g = v / 255.0, "blue" => self.b = v / 255.0, // 有些 Mesh 是存 float
                    "opacity" => self.opacity = v,
                    "scale_0" => self.scale_0 = v, "scale_1" => self.scale_1 = v, "scale_2" => self.scale_2 = v,
                    "rot_0" => self.rot_0 = v, "rot_1" => self.rot_1 = v, "rot_2" => self.rot_2 = v, "rot_3" => self.rot_3 = v,
                    _ => {
                        if key.starts_with("f_rest_") {
                            if let Some(index_str) = key.strip_prefix("f_rest_") {
                                if let Ok(index) = index_str.parse::<usize>() {
                                    if index < 45 { self.f_rest[index] = v; }
                                }
                            }
                        }
                    }
                }
            },
            Property::UChar(v) => {
                // 🌟 標準 Mesh 的顏色通常存在這裡 (0~255)
                match key.as_str() {
                    "red" => self.r = v as f32 / 255.0,
                    "green" => self.g = v as f32 / 255.0,
                    "blue" => self.b = v as f32 / 255.0,
                    _ => {}
                }
            },
            _ => {}
        }
    }
}

// =========================================================
// Mesh 解析器
// =========================================================
#[derive(Debug, Default)]
struct MeshFace {
    vertex_indices: Vec<i32>,
}

impl PropertyAccess for MeshFace {
    fn new() -> Self { MeshFace::default() }
    fn set_property(&mut self, key: String, property: Property) {
        if key == "vertex_indices" || key == "vertex_index" {
            if let Property::ListInt(indices) = property {
                self.vertex_indices = indices;
            }
        }
    }
}

fn parse_mesh_ply_from_memory(payload: &[u8]) -> Option<(Vec<f32>, Vec<f32>, Vec<i32>)> {
    let mut cursor = std::io::Cursor::new(payload);
    let p = ply_rs::parser::Parser::<GaussianPoint>::new();
    let face_parser = ply_rs::parser::Parser::<MeshFace>::new();
    
    let ply = p.read_ply(&mut cursor).ok()?;
    let mut verts = Vec::new();
    let mut colors = Vec::new();
    let mut faces = Vec::new();

    if let Some(vertices) = ply.payload.get("vertex") {
        for point in vertices {
            verts.push(point.x); verts.push(point.y); verts.push(point.z);
            // 🌟 智慧判斷顏色來源
            if point.r >= 0.0 {
                // 情況 A：這是一個標準 Mesh (讀到了 red, green, blue)
                colors.push(point.r);
                colors.push(point.g);
                colors.push(point.b);
            } else {
                // 情況 B：這是一個 3DGS 產生的 Mesh，只有 f_dc_0
                // 將 3DGS 球諧函數 (SH) 的直流分量轉換回正常 RGB 色彩
                let sh_c0 = 0.28209479177387814;
                colors.push((point.f_dc_0 * sh_c0 + 0.5).clamp(0.0, 1.0));
                colors.push((point.f_dc_1 * sh_c0 + 0.5).clamp(0.0, 1.0));
                colors.push((point.f_dc_2 * sh_c0 + 0.5).clamp(0.0, 1.0));
            }
        }
    }

    let mut cursor_face = std::io::Cursor::new(payload);
    if let Ok(ply_faces) = face_parser.read_ply(&mut cursor_face) {
        if let Some(face_elements) = ply_faces.payload.get("face") {
            for face in face_elements {
                if face.vertex_indices.len() == 3 {
                    faces.push(face.vertex_indices[0]);
                    faces.push(face.vertex_indices[1]);
                    faces.push(face.vertex_indices[2]);
                }
            }
        }
    }

    if verts.is_empty() || faces.is_empty() { return None; }
    Some((verts, colors, faces))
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

/* -------------------------------------------------------------------------- */
/*                                     GPU                                    */
/* -------------------------------------------------------------------------- */
// 實作 Drop 確保資源釋放 (優良習慣)
struct GpuGuard;
impl Drop for GpuGuard {
    fn drop(&mut self) {
        unsafe { free_gpu_memory(); }
    }
}

/* -------------------------------------------------------------------------- */
/*                                  STREAMING                                 */
/* -------------------------------------------------------------------------- */
#[derive(Debug)]
pub enum NetworkCommand {
    Subscribe {
        track_name: String,
        priority: u8,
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
) -> Result<Vec<u8>> {
    let pending_fetches = Arc::new(RwLock::new(BTreeMap::new()));
    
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
  pub window: bool // [YC] add: view directly or save as images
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
    let target_fps = 10;
    let width = 800;
    let height = 800;
    let max_total_points = 5_000_000; // 假設你整個場景疊加起來最多不會超過 500 萬點
    let floats_per_point = 59;

    // User Traces
    // let trace_path = "/home/syjintw/Desktop/dataset/nerf_synthetic/hotdog/transforms_train.json";
    let trace_path = "/home/syjintw/Desktop/dataset/traces/trace1.json";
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
    // [通道 B] Network Worker -> Render Thread (傳送解析好的點雲)
    // let (tx_data, rx_data) = std_mpsc::channel::<(Vec<f32>, usize, usize)>();
    let (tx_data, rx_data) = std_mpsc::channel::<(Vec<f32>, Vec<f32>, Vec<i32>)>();
    // [通道 C] Render Thread -> Save Thread (傳送圖片 RGB Buffer)
    // let (tx_img, rx_img) = std_mpsc::channel::<(Vec<u8>, usize)>();
    let (tx_img, rx_img) = std_mpsc::channel::<(Vec<u8>, Vec<f32>, usize)>();
    // [通道 D] Render Thread -> Scheduler (傳送即時的相機視角 Trace)
    let (tx_trace, mut rx_trace) = tokio_mpsc::unbounded_channel::<[f32; 3]>();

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
    let meta_payload = receive_single_file(&connection, meta_alias).await?;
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
    
    // =========================================================
    // Thread 1: 啟動 Save Worker (獨立 OS Thread，避免存檔卡頓)
    // =========================================================
    let output_thread_handle = if config.window {
        info!("[Client] 啟動 Window Player 模式...");
        thread::spawn(move || {
            let width = 800;
            let height = 800;
            
            // 1. 建立視窗
            let mut window = Window::new(
                "3DGS Streaming Player - MOQtail",
                width,
                height,
                WindowOptions::default(),
            ).expect("無法開啟播放器視窗！");

            // 限制視窗本身的更新率 (這裡設為 ~60FPS，但實際更新由 Render Thread 決定)
            window.limit_update_rate(Some(std::time::Duration::from_micros(16600)));

            // minifb 需要的格式是 ARGB 的 u32 陣列
            let mut window_buffer = vec![0u32; width * height];

            // 2. 持續接收渲染好的 RGB 畫面並播放
            while let Ok((rgb_buffer, _depth_buffer, frame_index)) = rx_img.recv() {
                // 如果使用者按了 ESC，或點擊了右上角的 [X] 關閉視窗
                if !window.is_open() || window.is_key_down(Key::Escape) {
                    info!("[Player] 🛑 視窗被關閉，停止播放。");
                    break;
                }

                // 將原本連續的 RGB u8 陣列，轉換成 minifb 需要的 0RGB u32 格式
                for i in 0..(width * height) {
                    let r = rgb_buffer[i * 3] as u32;
                    let g = rgb_buffer[i * 3 + 1] as u32;
                    let b = rgb_buffer[i * 3 + 2] as u32;
                    // 用 Bitwise Shift 組合成一個 u32 (0x00RRGGBB)
                    window_buffer[i] = (r << 16) | (g << 8) | b;
                }

                // 更新視窗畫面
                window.update_with_buffer(&window_buffer, width, height).unwrap();
                
                // 可以選擇印出目前幀數 (不想洗版可以註解掉)
                // info!("[Player] 📺 播放 Frame {}", frame_index);
            }
            
            info!("[Player] 播放器安全下班！");
        })
    } else {
        // info!("[Client] 啟動 Save to File 模式...");
        // thread::spawn(move || {
        //     while let Ok((rgb_buffer, frame_index)) = rx_img.recv() {
        //         let file_name = format!("/home/syjintw/Desktop/streaming/moqtail-client/apps/client/output/frame_{:04}.png", frame_index);
        //         let _ = image::save_buffer(
        //             &file_name, 
        //             &rgb_buffer, 
        //             width as u32, 
        //             height as u32, 
        //             image::ColorType::Rgb8
        //         ).unwrap();
        //         info!("[Save Worker] Frame {} 已成功寫入硬碟。", frame_index);
        //     }
        //     info!("[Save Worker] 所有圖片皆已存檔完畢，安全下班！");
        // })
        info!("[Client] 啟動 Save to File 模式...");
        thread::spawn(move || {
            while let Ok((rgb_buffer, depth_buffer, frame_index)) = rx_img.recv() {
                // 1. 存 RGB 圖片
                let rgb_name = format!("/home/syjintw/Desktop/streaming/moqtail-client/apps/client/output/frame_rgb_{:04}.png", frame_index);
                let _ = image::save_buffer(&rgb_name, &rgb_buffer, width as u32, height as u32, image::ColorType::Rgb8).unwrap();
                // 2. 存 Depth 圖片 (將 0.0~1.0 的 f32 轉換為 0~255 的 u8 灰階)
                let mut depth_u8 = Vec::with_capacity(width * height);
                for &d in depth_buffer.iter() {
                    // 通常越近的值越小(0.0)，越遠越大(1.0)，這裡轉成 u8
                    let pixel_val = (d.clamp(0.0, 1.0) * 255.0) as u8;
                    depth_u8.push(pixel_val);
                }
                let depth_name = format!("/home/syjintw/Desktop/streaming/moqtail-client/apps/client/output/frame_depth_{:04}.png", frame_index);
                // 注意：深度圖是單通道灰階，所以用 L8
                let _ = image::save_buffer(&depth_name, &depth_u8, width as u32, height as u32, image::ColorType::L8).unwrap();
                info!("[Save Worker] Frame {} 已成功寫入 RGB 與 Depth 圖片。", frame_index);
            }
            info!("[Save Worker] 所有圖片皆已存檔完畢，安全下班！");
        })
    };

    // =========================================================
    // Thread 2: 啟動 Scheduler (要完 3 個 Chunk 後進入空轉)
    // =========================================================
    tokio::spawn(async move {
        my_custom_scheduler(scene_metadata, rx_trace, tx_req).await;
    });

    // =========================================================
    // Thread 3: 啟動 Render Thread (只管畫圖)
    // =========================================================
    // thread::spawn(move || {
    //     let frame_duration = Duration::from_secs_f32(1.0 / target_fps as f32);

    //     let mut rgb_buffer = vec![0u8; (width * height * 3) as usize];
    //     // 初始化 GPU 記憶體 (挖好最大的 VRAM 空間)
    //     unsafe { 
    //         init_gpu_memory(max_total_points, floats_per_point);
    //     }

    //     // --- 階段 1: 冷啟動等待 (信任 Scheduler 會發出請求) ---
    //     info!("[Render] 正在阻塞等待初始點雲 (等待 Scheduler 觸發網路下載)...");
    //     // 這裡會卡死，直到 Network 收到 point_cloud_0 並送過來
    //     if let Ok((init_buffer, num_points, fpp)) = rx_data.recv() {
    //         info!("[Render] 收到初始點雲，上傳至 GPU ({} 點)...", num_points);
    //         unsafe { update_gaussians_on_gpu(init_buffer.as_ptr(), num_points, fpp); }
    //     }

    //     // --- 階段 2: 30 FPS 即時渲染迴圈 ---
    //     info!("[Render] 進入 30 FPS 即時渲染迴圈...");
    //     for (frame_index, trace) in trace_list.iter().enumerate() {
    //         let frame_start = Instant::now();

    //         // A. 把當前視角丟給 Scheduler
    //         let _ = tx_trace.send(trace.cam_pos);

    //         // B. 檢查網路資料 (非阻塞，不卡渲染！)
    //         while let Ok((new_buffer, num_points, fpp)) = rx_data.try_recv() {
    //             info!("[Render] 背景收到新資料，正在更新 GPU (新增 {} 點)...", num_points);
    //             unsafe { update_gaussians_on_gpu(new_buffer.as_ptr(), num_points, fpp); }
    //         }

    //         // C. 執行 C++ 渲染
    //         unsafe {
    //             render_frame_with_camera(
    //                 frame_index as i32, 
    //                 rgb_buffer.as_mut_ptr(), 
    //                 width as i32, height as i32,
    //                 trace.view_matrix.as_ptr(), 
    //                 trace.full_proj_matrix.as_ptr(), 
    //                 trace.cam_pos.as_ptr(),
    //                 trace.tan_fovx, trace.tan_fovy,
    //             );
    //         }
            
    //         // 4. 丟給 Save Thread
    //         let _ = tx_img.send((rgb_buffer.clone(), frame_index));

    //         let elapsed = frame_start.elapsed();
    //         if elapsed < frame_duration {
    //             thread::sleep(frame_duration - elapsed);
    //         }
    //     }
    //     unsafe { 
    //         free_gpu_memory();
    //     }
    //     info!("[Render] 渲染迴圈結束！");
    // });
    
    // =========================================================
    // Thread 3: 啟動 Render Thread (純 Rust wgpu 渲染！)
    // =========================================================
    thread::spawn(move || {
        let frame_duration = Duration::from_secs_f32(1.0 / target_fps as f32);

        // 🌟 初始化 wgpu 渲染器 (阻塞等待非同步完成)
        let mut renderer = pollster::block_on(MeshRenderer::new(width as u32, height as u32));

        info!("[Render] 正在阻塞等待初始點雲...");
        // 🌟 接收到 Mesh 資料，上傳至 GPU
        if let Ok((verts, colors, faces)) = rx_data.recv() {
            info!("[Render] 收到初始點雲，上傳至 wgpu...");
            renderer.load_mesh(&verts, &colors, &faces);
        }

        info!("[Render] 進入即時渲染迴圈...");
        for (frame_index, trace) in trace_list.iter().enumerate() {
            let frame_start = Instant::now();

            let _ = tx_trace.send(trace.cam_pos);

            // 檢查網路資料
            while let Ok((verts, colors, faces)) = rx_data.try_recv() {
                info!("[Render] 背景收到新資料，正在更新 GPU...");
                renderer.load_mesh(&verts, &colors, &faces);
            }

            // 🌟 直接執行 wgpu 渲染，回傳 RGB 與 Depth Buffer
            let (rgb_buffer, depth_buffer) = pollster::block_on(renderer.render(&trace.full_proj_matrix));
            
            if tx_img.send((rgb_buffer, depth_buffer, frame_index)).is_err() {
                break;
            }

            let elapsed = frame_start.elapsed();
            if elapsed < frame_duration {
                thread::sleep(frame_duration - elapsed);
            }
        }
        info!("[Render] 渲染迴圈結束！");
    });

    // =========================================================
    // Thread 4: 主迴圈：Network Engine (專心處理網路請求與任務管理)
    // =========================================================
    let mut request_counter = 1;
    let mut active_tasks: HashMap<String, tokio::task::JoinHandle<()>> = HashMap::new();

    // 只要 Scheduler 或 Render 發送指令過來，這裡就會觸發
    while let Some(command) = rx_req.recv().await {
        match command {
            NetworkCommand::Subscribe { track_name, priority } => {
                info!("[Network Engine] 啟動下載任務: {}", track_name);
                
                let req_id = request_counter;
                request_counter += 1;
                
                let conn_clone = connection.clone();
                let ns = config.namespace.clone();
                let tx_data_clone = tx_data.clone();
                let track_clone = track_name.clone();
                let order = config.group_order;
                let forward = config.forward;

                // 派一個 Worker 去處理網路下載
                let handle = tokio::spawn(async move {
                    match subscribe_track(
                        &conn_clone, 
                        &ns, 
                        &track_clone, 
                        req_id, 
                        priority, 
                        order, 
                        forward
                    ).await {Ok((layer_alias, stream)) => {
                            match receive_single_file(&conn_clone, layer_alias).await {
                                Ok(payload) => {
                                    info!("[Network Worker] 下載成功，正在解析 {} ({} bytes)", track_clone, payload.len());
                                    // [YC] 3DGS
                                    // if let Some((flat_buffer, num_points, fpp)) = parse_ply_from_memory(&payload) {
                                    //     let _ = tx_data_clone.send((flat_buffer, num_points, fpp));
                                    // }
                                    // [YC] Mesh
                                    if let Some((verts, colors, faces)) = parse_mesh_ply_from_memory(&payload) {
                                        info!("[Network Worker] 成功解析 Mesh: {} 頂點, {} 個面片", verts.len()/3, faces.len()/3);
                                        let _ = tx_data_clone.send((verts, colors, faces));
                                    } else {
                                        error!("[Network Worker] Mesh PLY 解析失敗！請檢查檔案格式。");
                                    }
                                }
                                Err(e) => error!("下載 {} 失敗: {:?}", track_clone, e),
                            }
                            drop(stream);
                        }
                        Err(e) => error!("訂閱 {} 失敗: {:?}", track_clone, e),
                    }
                });

                active_tasks.insert(track_name, handle);
            }
            
            NetworkCommand::Drop { track_name } => {
                // 取出正在執行的任務並強制中止，釋放寶貴的網路頻寬！
                if let Some(handle) = active_tasks.remove(&track_name) {
                    info!("[Network Engine] 中止任務: {}", track_name);
                    handle.abort(); 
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

    // 等待存檔執行緒把 Channel 裡的圖片都消化完才准關機
    info!("[Client] ⏳ 等待 Save Worker 將所有圖片存入硬碟...");
    
    let _ = output_thread_handle.join();
    // let _ = player_thread_handle.join();

    info!("[Client] 所有任務皆已完成，優雅關閉連線！");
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

