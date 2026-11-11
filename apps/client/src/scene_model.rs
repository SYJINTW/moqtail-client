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

//! Data model shared by the scheduler (what to download) and the subscriber (download and GPU upload).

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

// One piece of scene data from the network worker to the render thread; the backends need different shapes.
pub enum SceneChunk {
    /// Vertices (3 f32 each), vertex colors (3 f32 each), triangle indices (3 i32 each)
    Mesh {
        tile_id: String,
        layer_id: u32,
        verts: Vec<f32>,
        colors: Vec<f32>,
        faces: Vec<i32>,
    },
    /// 3DGS / LapisGS: flattened num_points * floats_per_point f32 array
    Gaussians {
        tile_id: String,
        layer_id: u32,
        buffer: Vec<f32>,
        num_points: usize,
        floats_per_point: usize,
        resolution: f32,
    },
}

// Download state per (tile_id, layer_id), read by the scheduler; separate from TileRegistry, which only does LMG dependency gating.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerStatus {
    Requested,   // SUBSCRIBE/FETCH sent, no bytes yet
    Downloading, // receiving bytes, not yet parsed/derived
    Ready,       // sent to the render pipeline
    Failed,      // download, decode or parse failed
}
/// Shared by the scheduler and the network engine.
pub type DownloadStatusMap = Arc<TokioMutex<HashMap<(String, u32), LayerStatus>>>;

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
    pub track_name: String,      
    pub format: LayerFormat,
    pub codec: String,            // wire compression: "raw", "draco", "gzip", ...
    pub dependency: Vec<u32>,    
    pub num_points: usize,        // preallocates GPU memory
    pub size_bytes: usize,        // used by the scheduler for bandwidth
    pub resolutions: f32,        
}


#[derive(Debug)]
pub enum NetworkCommand {
    Subscribe {
        track_name: String,
        priority: u8,
        resolution: f32,
        /// Layer format declared in the metadata; selects the PLY parser after download
        format: LayerFormat,
    },
    Drop {
        track_name: String,
    },
    UpdatePriority {
        track_name: String,
        priority: u8
    },
}
