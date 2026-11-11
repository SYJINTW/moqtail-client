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

use super::RendererBackend;
use crate::mesh_renderer::MeshRenderer;
use crate::scene_model::SceneChunk;
use anyhow::Result;
use tracing::error;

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
        // wgpu buffers are allocated in upload() once the vertex count is known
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
        // full_proj_matrix is already view * proj, used as the shader view_proj
        self.renderer.render_into(full_proj_matrix, rgb_out, depth_out);
    }
    fn free(&mut self) {
    }
    fn produces_depth(&self) -> bool { true }
}
