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

// C++ FFI 函式宣告 (LMG)
unsafe extern "C" {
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
        let mut mesh_rgb = vec![0u8; (width * height * 3) as usize];
        let mut mesh_depth = vec![0f32; (width * height) as usize];
        self.mesh_renderer.render_into(full_proj_matrix, &mut mesh_rgb, Some(&mut mesh_depth));

        // 第二階段：把 mesh 的 RGB+depth 傳進 LMG，疊加渲染 Gaussian
        unsafe {
            lmg_render_frame_with_camera(
                frame_index,
                rgb_out.as_mut_ptr(),
                mesh_rgb.as_ptr(),
                mesh_depth.as_ptr(),
                width, height,
                view_matrix.as_ptr(), full_proj_matrix.as_ptr(), cam_pos.as_ptr(),
                tan_fovx, tan_fovy,
            );
        }
    }

    fn free(&mut self) { unsafe { lmg_free_gpu_memory(); } }

    fn produces_depth(&self) -> bool { false }
}
