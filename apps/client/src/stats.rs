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

use std::time::{Duration, Instant};
use tracing::{error, info};

pub struct ReceptionStats {
  pub total_received: u64,
  pub parse_errors: u64,
  pub sequence_gaps: u64,
  last_group: u64,
  last_object: u64,
  start_time: Instant,
}

impl ReceptionStats {
  pub fn new() -> Self {
    Self {
      total_received: 0,
      parse_errors: 0,
      sequence_gaps: 0,
      last_group: 0,
      last_object: 0,
      start_time: Instant::now(),
    }
  }

  /// Record a received object and validate sequence ordering.
  /// Returns true if the sequence is valid, false if a gap was detected.
  pub fn record_object(&mut self, group_id: u64, object_id: u64) -> bool {
    self.total_received += 1;

    if self.total_received == 1 {
      // First object, no sequence check needed
      self.last_group = group_id;
      self.last_object = object_id;
      return true;
    }

    let expected_next = (group_id == self.last_group && object_id == self.last_object + 1)
      || (group_id == self.last_group + 1 && object_id == 0);

    let sequence_ok = if expected_next {
      true
    } else {
      self.sequence_gaps += 1;
      false
    };

    self.last_group = group_id;
    self.last_object = object_id;
    sequence_ok
  }

  pub fn record_parse_error(&mut self) {
    self.parse_errors += 1;
  }

  pub fn elapsed_ms(&self) -> u128 {
    self.start_time.elapsed().as_millis()
  }

  pub fn report(&self) {
    info!(
      "Reception stats: total={}, last=group:{}/object:{}, errors={}, gaps={}, elapsed={}ms",
      self.total_received,
      self.last_group,
      self.last_object,
      self.parse_errors,
      self.sequence_gaps,
      self.elapsed_ms()
    );

    if self.parse_errors == 0 && self.sequence_gaps == 0 {
      info!("All objects received with correct sequence");
    } else {
      info!(
        "Found {} parse errors and {} sequence gaps",
        self.parse_errors, self.sequence_gaps
      );
    }
  }
}

// =========================================================
// Download / Render Log — 每個 layer 下載一筆、每個 frame 渲染一筆，
// 供 subscriber 在跑完之後彙整、輸出 CSV/摘要。
// =========================================================
#[derive(Debug, Clone, serde::Serialize)]
pub struct DownloadLogEntry {
  pub timestamp_ms: u128,      // wall clock (epoch ms)，方便對到其他系統的 log
  pub track_name: String,
  pub tile_id: String,
  pub layer_id: u32,
  pub relay_url: String,       // 你連線用的 relay 位址
  pub codec: String,               // 這個 layer 用的 codec
  pub subscribe_rtt_ms: f64,   // 送出 SUBSCRIBE -> 收到 SubscribeOk
  pub ttfb_ms: f64,            // SubscribeOk -> 收到第一個 object (Time to First Byte)
  pub download_ms: f64,        // 第一個 object -> 收完整份
  pub decode_ms: f64,              // 解碼耗時
  pub total_ms: f64,           // 從頭到尾
  pub compressed_bytes: usize,     // 壓縮後大小（原本的 size_bytes 改名更清楚）
  pub decompressed_bytes: usize,   // 解壓縮後大小
  pub throughput_mbps: f64,
  pub cache_hit_guess: bool,        // 用 TTFB 猜的，非權威，見下方說明
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct RenderLogEntry {
  pub trace_index: usize,
  pub expected_time_sec: f64,
  pub timestamp_ms: u128,
  pub render_ms: f64,
  pub upload_count: usize,
  pub upload_ms: f64,
}

pub fn print_render_summary(entries: &[RenderLogEntry], total_elapsed: Duration, target_fps: u32) {
  if entries.is_empty() {
    info!("[Render Summary] No frames were rendered, unable to generate analysis.");
    return;
  }

  let n = entries.len();
  let total_secs = total_elapsed.as_secs_f64();
  let actual_fps = n as f64 / total_secs;

  let render_times: Vec<f64> = entries.iter().map(|e| e.render_ms).collect();
  let upload_times: Vec<f64> = entries.iter().map(|e| e.upload_ms).collect();

  let mean = |v: &[f64]| -> f64 { v.iter().sum::<f64>() / v.len() as f64 };
  let max = |v: &[f64]| -> f64 { v.iter().cloned().fold(f64::MIN, f64::max) };
  let min = |v: &[f64]| -> f64 { v.iter().cloned().fold(f64::MAX, f64::min) };

  info!("========================================");
  info!("[Render Summary] Rendering Statistics Summary");
  info!("========================================");
  info!("Frames actually rendered: {}", n);
  info!("Total elapsed time: {:.2}s", total_secs);
  info!("Target FPS: {} | Actual rendered FPS: {:.2}", target_fps, actual_fps);
  info!("----------------------------------------");
  info!("Render time (ms)  — mean: {:.2} | max: {:.2} | min: {:.2}", mean(&render_times), max(&render_times), min(&render_times));
  info!("Upload time (ms)  — mean: {:.2} | max: {:.2}", mean(&upload_times), max(&upload_times));
  info!("========================================");
}

/// 把渲染出的 depth buffer 轉成灰階 PNG 存檔，方便肉眼檢查景深是否正確。
pub fn save_depth_preview(output_dir: &str, frame_index: usize, depth: &[f32], width: usize, height: usize) {
  let (mut near, mut far) = (f32::MAX, f32::MIN);
  for &d in depth.iter().filter(|d| **d > 0.0 && d.is_finite()) {
    near = near.min(d);
    far = far.max(d);
  }
  let span = if far > near { far - near } else { 1.0 };

  let preview: Vec<u8> = depth
    .iter()
    .map(|&d| {
      if d <= 0.0 || !d.is_finite() {
        0 // 背景
      } else {
        // 越近越亮，方便肉眼判斷前後關係
        (255.0 * (1.0 - (d - near) / span)).clamp(1.0, 255.0) as u8
      }
    })
    .collect();

  let file_name = format!("{}/depth_{:04}.png", output_dir, frame_index);
  if let Err(e) = image::save_buffer(&file_name, &preview, width as u32, height as u32, image::ColorType::L8) {
    error!("[Save Worker] 寫入 {} 失敗: {:?}", file_name, e);
  }
}
