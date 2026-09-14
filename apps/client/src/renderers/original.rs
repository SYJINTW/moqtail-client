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

use super::{RendererBackend, warn_unexpected_chunk};
use crate::scene_model::SceneChunk;

// C++ FFI 函式宣告 (Original 3DGS)
unsafe extern "C" {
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
