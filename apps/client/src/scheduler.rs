// 檔案：apps/client/src/scheduler.rs

use std::collections::VecDeque;
use std::time::Duration;
use tokio::sync::mpsc::{Sender, UnboundedReceiver};
use tracing::info;

// 引入你原本寫在 subscriber 裡面的定義
use crate::subscriber::{NetworkCommand, SceneMetadata, LayerFormat, LayerStatus, DownloadStatusMap};

/// 獨立的 Scheduler 演算法 1：Base-Layer First 策略
pub async fn my_custom_scheduler(
    scene_metadata: SceneMetadata,
    mut rx_trace: UnboundedReceiver<[f32; 3]>,
    tx_req: Sender<NetworkCommand>,
    status: DownloadStatusMap,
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

    let mut interval = tokio::time::interval(Duration::from_secs(1));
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

/// 專門用來驗證 dependency gating 是否生效的測試排程。
/// 對每個「同時有 base + enhancement」的 tile，依序：
/// 先訂閱 enhancement layer、延遲、再訂閱它依賴的 base layer，
/// 藉此強迫製造「enhancement 先到、base 後到」的情境，觀察 log 有沒有正確擋住。
pub async fn dependency_gating_test_scheduler(
    scene_metadata: SceneMetadata,
    _rx_trace: UnboundedReceiver<[f32; 3]>,
    tx_req: Sender<NetworkCommand>,
    _status: DownloadStatusMap,
) {
    info!("[GatingTest] ===== 開始 Dependency Gating 驗證測試 =====");

    // 找出所有「同時有 base（dependency 空）+ enhancement（dependency 非空）」的 tile，
    // 依 metadata 裡原本的順序測試（不用 find，改用 filter 拿全部）
    let target_tiles: Vec<_> = scene_metadata.tiles.iter().filter(|t| {
        let has_base = t.layers.iter().any(|l| l.dependency.is_empty());
        let has_enhancement = t.layers.iter().any(|l| !l.dependency.is_empty());
        has_base && has_enhancement
    }).collect();

    if target_tiles.is_empty() {
        info!("[GatingTest] 找不到任何同時有 base+enhancement 的 tile，無法測試，直接結束。");
        return;
    }

    info!("[GatingTest] 共找到 {} 個可測試的 tile，將依序測試", target_tiles.len());

    for (idx, tile) in target_tiles.iter().enumerate() {
        let enhancement_layer = tile.layers.iter().find(|l| !l.dependency.is_empty()).unwrap();
        let base_layer_id = enhancement_layer.dependency[0];
        let base_layer = tile.layers.iter().find(|l| l.layer_id == base_layer_id).unwrap();

        info!(
            "[GatingTest] ----- 第 {} 個 tile: {} (enhancement layer_id={} 依賴 base layer_id={}) -----",
            idx + 1, tile.tile_id, enhancement_layer.layer_id, base_layer.layer_id
        );

        info!(
            "[GatingTest] 步驟 A：訂閱 tile={} 的 enhancement layer（track={}），預期會被 TileRegistry 暫存",
            tile.tile_id, enhancement_layer.track_name
        );
        let _ = tx_req.send(NetworkCommand::Subscribe {
            track_name: enhancement_layer.track_name.clone(),
            priority: 0,
            resolution: enhancement_layer.resolutions,
            format: enhancement_layer.format.clone(),
        }).await;

        info!("[GatingTest] 刻意延遲 5 秒，此時去看 log 應該要看到 [TileRegistry] ⏸️ 暫存 的訊息");
        tokio::time::sleep(Duration::from_secs(5)).await;

        info!(
            "[GatingTest] 步驟 B：訂閱 tile={} 的 base layer（track={}），預期會觸發連帶解鎖",
            tile.tile_id, base_layer.track_name
        );
        let _ = tx_req.send(NetworkCommand::Subscribe {
            track_name: base_layer.track_name.clone(),
            priority: 0,
            resolution: base_layer.resolutions,
            format: base_layer.format.clone(),
        }).await;

        // 給這個 tile 的下載與 gating 處理一點時間完成，再進行下一個 tile，
        // 避免不同 tile 的請求交錯在一起，log 會比較好對照
        info!("[GatingTest] 等待 5 秒讓這個 tile 的請求處理完成，再進行下一個 tile");
        tokio::time::sleep(Duration::from_secs(5)).await;
    }

    info!("[GatingTest] ===== 所有 tile 測試請求已送出 =====");
    info!("[GatingTest] 預期每個 tile 都會看到順序：⏸️ 暫存(enhancement) → ✅ 放行(base) → 🔓 連帶解鎖(enhancement)");

    // 保持存活一段時間讓你看到最後一個 tile 的後續 log
    tokio::time::sleep(Duration::from_secs(5)).await;
    info!("[GatingTest] 測試排程結束。");
}

/// 「正常順序」測試排程：跟 dependency_gating_test_scheduler 相反，
/// 依序 tile-by-tile 送出 base layer -> enhancement layer，完全不觸發 gating 暫存，
/// 拿來當作 baseline 對照組（比較兩種順序下 render 出來的畫面/log 差異）。
pub async fn base_first_in_order_scheduler(
    scene_metadata: SceneMetadata,
    _rx_trace: UnboundedReceiver<[f32; 3]>,
    tx_req: Sender<NetworkCommand>,
    _status: DownloadStatusMap,
) {
    info!("[InOrderTest] ===== 開始「Base-First 依序送出」測試 =====");

    // 找出所有「同時有 base（dependency 空）+ enhancement（dependency 非空）」的 tile，
    // 跟 dependency_gating_test_scheduler 用同一組篩選條件，方便對照。
    let target_tiles: Vec<_> = scene_metadata.tiles.iter().filter(|t| {
        let has_base = t.layers.iter().any(|l| l.dependency.is_empty());
        let has_enhancement = t.layers.iter().any(|l| !l.dependency.is_empty());
        has_base && has_enhancement
    }).collect();

    if target_tiles.is_empty() {
        info!("[InOrderTest] 找不到任何同時有 base+enhancement 的 tile，無法測試，直接結束。");
        return;
    }

    info!("[InOrderTest] 共找到 {} 個可測試的 tile，將依序測試", target_tiles.len());

    for (idx, tile) in target_tiles.iter().enumerate() {
        let base_layer = tile.layers.iter().find(|l| l.dependency.is_empty()).unwrap();
        let enhancement_layer = tile.layers.iter().find(|l| !l.dependency.is_empty()).unwrap();

        info!(
            "[InOrderTest] ----- 第 {} 個 tile: {} (base layer_id={}, enhancement layer_id={}) -----",
            idx + 1, tile.tile_id, base_layer.layer_id, enhancement_layer.layer_id
        );

        info!(
            "[InOrderTest] 步驟 A：訂閱 tile={} 的 base layer（track={}）",
            tile.tile_id, base_layer.track_name
        );
        let _ = tx_req.send(NetworkCommand::Subscribe {
            track_name: base_layer.track_name.clone(),
            priority: 0,
            resolution: base_layer.resolutions,
            format: base_layer.format.clone(),
        }).await;

        info!(
            "[InOrderTest] 步驟 B：訂閱 tile={} 的 enhancement layer（track={}），預期立即放行（base 已在路上或已完成）",
            tile.tile_id, enhancement_layer.track_name
        );
        let _ = tx_req.send(NetworkCommand::Subscribe {
            track_name: enhancement_layer.track_name.clone(),
            priority: 0,
            resolution: enhancement_layer.resolutions,
            format: enhancement_layer.format.clone(),
        }).await;

        // 給這個 tile 的下載/decode/derive 一點時間完成，再進行下一個 tile
        info!("[InOrderTest] 等待 3 秒讓這個 tile 處理完成，再進行下一個 tile");
        tokio::time::sleep(Duration::from_secs(3)).await;
    }

    info!("[InOrderTest] ===== 所有 tile 已依序送出 =====");
    tokio::time::sleep(Duration::from_secs(3)).await;
    info!("[InOrderTest] 測試排程結束。");
}