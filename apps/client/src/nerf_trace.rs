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
//! Reads a NeRF Synthetic `transforms.json` into the camera trace the 3DGS rasterizer takes
//! (view_matrix / full_proj_matrix use the same column-major layout as [`crate::camera_math`]; change both together).

use serde::Deserialize;
use std::fs::File;
use std::io::BufReader;

#[derive(Deserialize, Debug)]
pub struct NeRfDatasetJson {
    pub camera_angle_x: f32,
    pub frames: Vec<NeRfFrameJson>,
}

#[derive(Deserialize, Debug)]
pub struct NeRfFrameJson {
    #[serde(default)] // VCUTS trajectory_gen frames have no file_path
    pub file_path: String,
    pub transform_matrix: [[f32; 4]; 4],
    #[serde(default)] // seconds; written by data/make_path.py and VCUTS trajectory_gen, absent in NeRF datasets
    pub t: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct FrameTrace {
    pub cam_pos: [f32; 3],
    pub view_matrix: [f32; 16],
    pub full_proj_matrix: [f32; 16],
    pub tan_fovx: f32,
    pub tan_fovy: f32,
}

// Row-major flat 4x4 matrix product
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

// Projection matrix as in the Inria 3DGS reference
fn get_projection_matrix(znear: f32, zfar: f32, tan_fovx: f32, tan_fovy: f32) -> [f32; 16] {
    let mut p = [0.0; 16];
    // Inria layout (column-major in CUDA, transposed in PyTorch)
    p[0] = 1.0 / tan_fovx;
    p[5] = 1.0 / tan_fovy;
    p[10] = zfar / (zfar - znear);
    p[11] = 1.0;
    p[14] = -(zfar * znear) / (zfar - znear);
    p
}

pub fn load_traces_from_nerf_json(json_path: &str, height_over_width: f32, fps: u32) -> Result<Vec<FrameTrace>, Box<dyn std::error::Error>> {
    let file = File::open(json_path)?;
    let reader = BufReader::new(file);
    let dataset: NeRfDatasetJson = serde_json::from_reader(reader)?;

    // The render loop plays one pose per frame at `fps` and ignores timestamps, so a trace made at
    // another rate would play too fast or too slow. Refuse it instead.
    // ponytail: checks the first step only; resample by `t` if traces with uneven steps ever appear.
    if let [a, b, ..] = dataset.frames.as_slice() {
        if let (Some(t0), Some(t1)) = (a.t, b.t) {
            let trace_fps = 1.0 / (t1 - t0);
            if (trace_fps - fps as f64).abs() > 0.01 * fps as f64 {
                return Err(format!("{}: trace is {:.2} fps, client renders at {} fps; pass --fps {:.0}", json_path, trace_fps, fps, trace_fps).into());
            }
        }
    }

    let fovx = dataset.camera_angle_x;
    let tan_fovx = (fovx * 0.5).tan();
    let tan_fovy = tan_fovx * height_over_width; // camera_angle_x is horizontal FOV

    let znear = 0.2f32;
    let zfar = 1.0e6f32; // no practical far plane: 100 units cut off distant parts of large scenes
    let proj_mat = get_projection_matrix(znear, zfar, tan_fovx, tan_fovy);

    let mut traces = Vec::new();

    for frame in dataset.frames {
        let c2w = frame.transform_matrix;

        // camera position in world coordinates (translation of c2w)
        let cam_pos = [c2w[0][3], c2w[1][3], c2w[2][3]];

        // Blender to COLMAP/3DGS axes: flip Y and Z
        let r_c2w = [
            [ c2w[0][0], -c2w[0][1], -c2w[0][2] ],
            [ c2w[1][0], -c2w[1][1], -c2w[1][2] ],
            [ c2w[2][0], -c2w[2][1], -c2w[2][2] ],
        ];

        // world-to-camera: R_w2c = R_c2w^T (orthogonal)
        let r_w2c = [
            [ r_c2w[0][0], r_c2w[1][0], r_c2w[2][0] ],
            [ r_c2w[0][1], r_c2w[1][1], r_c2w[2][1] ],
            [ r_c2w[0][2], r_c2w[1][2], r_c2w[2][2] ],
        ];

        // t_w2c = -R_w2c * cam_pos
        let t_w2c = [
            -(r_w2c[0][0] * cam_pos[0] + r_w2c[0][1] * cam_pos[1] + r_w2c[0][2] * cam_pos[2]),
            -(r_w2c[1][0] * cam_pos[0] + r_w2c[1][1] * cam_pos[1] + r_w2c[1][2] * cam_pos[2]),
            -(r_w2c[2][0] * cam_pos[0] + r_w2c[2][1] * cam_pos[1] + r_w2c[2][2] * cam_pos[2]),
        ];

        // view_matrix in the 3DGS memory layout
        let view_matrix: [f32; 16] = [
            r_w2c[0][0], r_w2c[1][0], r_w2c[2][0], 0.0,
            r_w2c[0][1], r_w2c[1][1], r_w2c[2][1], 0.0,
            r_w2c[0][2], r_w2c[1][2], r_w2c[2][2], 0.0,
            t_w2c[0],    t_w2c[1],    t_w2c[2],    1.0,
        ];

        // full_proj_matrix = view_matrix * proj_mat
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
