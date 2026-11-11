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

// Renderer backends behind one trait for GPU upload and rendering.
//
// To add a backend: add a file in renderers/, declare it with `mod`, add a variant to crate::models::RasterizerType
// and a match arm in create_renderer().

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
    /// Uploads a received scene chunk to the GPU
    fn upload(&mut self, chunk: SceneChunk);
    fn render(
        &self,
        frame_index: i32, rgb_out: &mut [u8], depth_out: Option<&mut [f32]>, width: i32, height: i32,
        view_matrix: &[f32; 16], full_proj_matrix: &[f32; 16], cam_pos: &[f32; 3],
        tan_fovx: f32, tan_fovy: f32
    );
    fn free(&mut self);
    /// Whether render() fills depth_out (only Mesh does)
    fn produces_depth(&self) -> bool { false }
}

/// Shared by the 3DGS backends: a Mesh chunk means the metadata's rasterizer and layer format disagree
fn warn_unexpected_chunk(backend: &str, chunk: &SceneChunk) {
    if let SceneChunk::Mesh { .. } = chunk {
        error!("[Render] {} 後端收到 Mesh 資料，請檢查 Metadata 的 rasterizer.backend 與 layer.format 是否一致。", backend);
    }
}

/// Creates the backend for the rasterizer type declared in the metadata.
/// The only place that knows every backend; the render thread uses the trait afterwards.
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
