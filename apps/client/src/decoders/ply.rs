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

//! 把下載完（已經還原成標準 PLY，或者 LMG bundle）的 payload bytes
//! 解析成可以直接餵給 renderer 的 [`SceneChunk`]。
//!
//! 跟 `decoders/` 底下其他 codec（raw/gzip/draco）不同：那些負責把「壓縮過的 bytes」
//! 還原成「標準 PLY bytes」，這裡則是再往下一層，把「標準 PLY bytes」解析成場景資料。

use crate::scene_model::{LayerFormat, SceneChunk};
use ply_rs::parser::Parser;
use ply_rs::ply::{Property, PropertyAccess};
use std::io::Cursor;
use tracing::{error, warn};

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

fn parse_ply_from_memory(payload: &[u8]) -> Option<(Vec<f32>, usize, usize)> {
    // 🌟 魔法在這裡：Cursor 會把 Vec<u8> 包裝成一個「虛擬檔案」，讓 Parser 可以讀取
    let mut cursor = Cursor::new(payload);

    let p = Parser::<GaussianPoint>::new();
    // read_ply 只要是有實作 BufRead 的東西都能吃，Cursor 剛好有實作！
    let ply = p.read_ply(&mut cursor).ok()?;

    let floats_per_point = 59;
    // f_rest is channel-major: k coefficients per channel (15 for SH degree 3, 8 / 3 / 0 for degree 2 / 1 / 0).
    // The buffer always holds 15 per channel; missing higher bands stay 0, which renders as the lower degree.
    let k = ply.header.elements.get("vertex")
        .map(|e| e.properties.keys().filter(|n| n.starts_with("f_rest_")).count() / 3)
        .unwrap_or(15);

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
            for c in 0..3 {
                for j in 0..15 {
                    flat_buffer.push(if j < k { point.f_rest[c * k + j] } else { 0.0 });
                }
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
pub fn parse_layer_payload(payload: &[u8], format: &LayerFormat, resolution: f32, tile_id: String, layer_id: u32) -> Option<SceneChunk> {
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
pub fn derive_lmg_gaussians(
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

#[cfg(test)]
mod tests {
    use super::parse_ply_from_memory;

    // SH degree 1 without normals: 3 f_rest per channel must land at slots 0..3, 15..18, 30..33 of the 45.
    #[test]
    fn sh1_rest_lands_in_channel_slots() {
        let mut props = vec!["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"].into_iter().map(String::from).collect::<Vec<_>>();
        props.extend((0..9).map(|i| format!("f_rest_{i}")));
        props.extend(["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"].map(String::from));
        let mut ply = format!("ply\nformat binary_little_endian 1.0\nelement vertex 1\n{}end_header\n",
            props.iter().map(|p| format!("property float {p}\n")).collect::<String>()).into_bytes();
        for i in 0..props.len() {
            ply.extend_from_slice(&(i as f32).to_le_bytes());
        }
        let (buf, n, fpp) = parse_ply_from_memory(&ply).unwrap();
        assert_eq!((n, fpp), (1, 59));
        let rest = &buf[6..51];
        for c in 0..3 {
            for j in 0..15 {
                let want = if j < 3 { (6 + c * 3 + j) as f32 } else { 0.0 };
                assert_eq!(rest[c * 15 + j], want, "channel {c} coeff {j}");
            }
        }
        assert_eq!(buf[51], 15.0); // opacity follows f_rest
    }
}
