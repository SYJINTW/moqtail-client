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

// =========================================================
// Renderer Backend：把上傳到 GPU / 畫面渲染的邏輯統一成一個 Trait。
//
// 要新增一個渲染後端，照這個步驟：
//   1. 在 renderers/ 底下新增一個檔案（例如 my_backend.rs），實作 RendererBackend trait
//   2. 在這個檔案上面 `mod my_backend;`
//   3. 在 crate::models::RasterizerType 加一個對應的 variant
//   4. 在 create_renderer() 裡加一個 match arm
// 不需要碰 subscriber::run() 裡任何其他的 orchestration 邏輯。
// =========================================================

mod original;
mod lapis;
mod mesh;
mod lmg;

pub use original::OriginalRasterizer;
pub use lapis::LapisRasterizer;
pub use mesh::MeshRasterizer;
pub use lmg::LmgRasterizer;

use crate::models::RasterizerType;
use crate::scene_model::SceneChunk;
use tracing::{error, info};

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

/// 3DGS 家族共用：收到 Mesh 資料代表 Metadata 的 rasterizer 與 layer format 對不起來
fn warn_unexpected_chunk(backend: &str, chunk: &SceneChunk) {
    if let SceneChunk::Mesh { .. } = chunk {
        error!("[Render] {} 後端收到 Mesh 資料，請檢查 Metadata 的 rasterizer.backend 與 layer.format 是否一致。", backend);
    }
}

/// 依設定檔宣告的 rasterizer 種類，建立對應的渲染後端。
/// 這是唯一需要知道所有後端存在的地方——render thread 拿到 `Box<dyn RendererBackend>`
/// 之後，接下來完全透過 trait 呼叫，不必再知道實際是哪一種後端。
pub fn create_renderer(rasterizer_type: RasterizerType, width: u32, height: u32) -> Option<Box<dyn RendererBackend>> {
    match rasterizer_type {
        RasterizerType::Gaussian => {
            info!("[Render] 偵測到 Original 3DGS 配置，初始化原版渲染引擎...");
            Some(Box::new(OriginalRasterizer))
        }
        RasterizerType::LAPISGS => {
            info!("[Render] 偵測到 LapisGS 配置，初始化 Lapis 渲染引擎...");
            Some(Box::new(LapisRasterizer))
        }
        RasterizerType::Mesh => {
            info!("[Render] 偵測到 Mesh 配置，初始化 wgpu 網格渲染引擎...");
            match MeshRasterizer::new(width, height) {
                Ok(mesh) => Some(Box::new(mesh)),
                Err(e) => {
                    error!("[Render] {:?}", e);
                    None
                }
            }
        }
        RasterizerType::LMG => {
            info!("[Render] 偵測到 LMG 配置，初始化 LMG 渲染引擎...");
            match LmgRasterizer::new(width, height) {
                Ok(lmg) => Some(Box::new(lmg)),
                Err(e) => {
                    error!("[Render] {:?}", e);
                    None
                }
            }
        }
    }
}
