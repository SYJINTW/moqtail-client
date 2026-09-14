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

//! 場景與網路層共用的資料模型。
//!
//! 這裡的型別同時被 `scheduler`（決定下載什麼）跟 `subscriber`（實際下載/上傳到 GPU）
//! 使用，是兩者之間的共用詞彙，所以獨立成自己的檔案，不歸屬任何一邊。

use crate::models::RasterizerConfig;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::Mutex as TokioMutex;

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
