// 檔案：apps/client/src/scheduler.rs

use std::collections::VecDeque;
use std::time::Duration;
use tokio::sync::mpsc::{Sender, UnboundedReceiver};
use tracing::info;

// 引入你原本寫在 subscriber 裡面的定義
use crate::subscriber::{NetworkCommand, SceneMetadata, LayerFormat};

/// 獨立的 Scheduler 演算法 1：Base-Layer First 策略
pub async fn my_custom_scheduler(
    scene_metadata: SceneMetadata,
    mut rx_trace: UnboundedReceiver<[f32; 3]>,
    tx_req: Sender<NetworkCommand>,
) {
    let mut trace_window = VecDeque::new();
    let window_size = 30;

    info!("[Scheduler] 裝載決策地圖完畢！總共有 {} 個 Tiles。", scene_metadata.total_tiles);

    // 1. 預先規劃「下載清單 (Queue)」
    let mut request_queue: Vec<(String, f32, LayerFormat)> = Vec::new();
    let max_layers = 10; 
    for layer_idx in 0..max_layers {
        let mut added_any = false;
        for tile in &scene_metadata.tiles {
            if let Some(layer) = tile.layers.iter().find(|l| l.layer_id == layer_idx) {
                request_queue.push((layer.track_name.clone(), layer.resolutions, layer.format.clone()));
                added_any = true;
            }
        }
        if !added_any { break; }
    }
    
    info!("[Scheduler] 規劃好的下載順序總共 {} 筆：", request_queue.len());
    for (i, (track_name, res, format)) in request_queue.iter().enumerate() {
        info!("  [{}] {} (res: {}, format: {:?})", i, track_name, res, format);
    }

    let total_requests = request_queue.len();
    let mut current_req_idx = 0;

    // 2. 手動發出冷啟動請求
    if current_req_idx < total_requests {
        let (target_track, target_res, target_format) = request_queue[current_req_idx].clone();
        info!("[Scheduler] 觸發冷啟動！發送首個請求: {}", target_track);
        
        if tx_req.send(NetworkCommand::Subscribe {
            track_name: target_track,
            priority: 0, 
            resolution: target_res,
            format: target_format,
        }).await.is_err() {
            return;
        }
        current_req_idx += 1;
    }

    // 3. 原地等待 Renderer 完成冷啟動
    info!("[Scheduler] ⏳ 等待 Renderer 下載完成並開始畫第一幀...");
    if let Some(first_cam_pos) = rx_trace.recv().await {
        trace_window.push_back(first_cam_pos);
        info!("[Scheduler] 收到 Renderer 起跑訊號！正式啟動排程計時器！");
    } else {
        return;
    }

    let mut interval = tokio::time::interval(Duration::from_secs(3));
    interval.tick().await; 

    // 4. 開始週期排程
    loop {
        tokio::select! {
            msg = rx_trace.recv() => {
                match msg {
                    Some(cam_pos) => {
                        if trace_window.len() >= window_size {
                            trace_window.pop_front();
                        }
                        trace_window.push_back(cam_pos);
                    }
                    None => {
                        info!("[Scheduler] 渲染引擎已畫完所有 User Trace，準備自動關閉系統！");
                        break; 
                    }
                }
            }
            
            _ = interval.tick() => {
                if current_req_idx < total_requests {
                    let (target_track, target_res, target_format) = request_queue[current_req_idx].clone();
                    info!("[Scheduler] 觸發定時排程！發送請求: {}", target_track);

                    if tx_req.send(NetworkCommand::Subscribe {
                        track_name: target_track,
                        priority: 1, 
                        resolution: target_res,
                        format: target_format,
                    }).await.is_err() {
                        break; 
                    }
                    current_req_idx += 1;
                } else {
                    info!("[Scheduler] 閒置中，已索取所有規劃的點雲，等待 Renderer 畫完...");
                }
            }
        }
    }
}