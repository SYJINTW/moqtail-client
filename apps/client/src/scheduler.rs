// 檔案：apps/client/src/scheduler.rs

use std::collections::VecDeque;
use std::time::Duration;
use tokio::sync::mpsc::{Sender, UnboundedReceiver};
use tracing::info;

// 引入你原本寫在 subscriber 裡面的定義
use crate::scene_model::{NetworkCommand, SceneMetadata, LayerFormat, LayerStatus, DownloadStatusMap, TileInfo, LayerInfo};
use crate::viewport_predictor::{ViewportPredictor, ViewportSample};
use crate::network_predictor::{NetworkPredictor, NetworkSample};
use crate::visibility::visible_in_window;

/// 獨立的 Scheduler 演算法 1：Base-Layer First 策略
pub async fn my_custom_scheduler(
    scene_metadata: SceneMetadata,
    mut rx_trace: UnboundedReceiver<ViewportSample>,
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
    _rx_trace: UnboundedReceiver<ViewportSample>,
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
    _rx_trace: UnboundedReceiver<ViewportSample>,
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


/// 決策視窗常數。先固定，對應架構討論裡的 baseline：
/// - DECISION_WINDOW_MS：多久重新決策一次
/// - PREDICT_HORIZON_MS：預測未來多久的軌跡 (資料傳輸/decode 需要時間，
///   所以看的是一段窗口而不是單一時間點)
/// - PREDICT_STEP_MS：軌跡取樣間隔
const DECISION_WINDOW_MS: u64 = 500;
const PREDICT_HORIZON_MS: f64 = 1000.0;
const PREDICT_STEP_MS: f64 = 200.0;

struct ScoredLayer<'a> {
    tile: &'a TileInfo,
    layer: &'a LayerInfo,
    is_base: bool,
    distance: f32,
    visible: bool,
}

/// 依 guideline 排序：可見 > base layer > 近的優先。
fn score_and_sort<'a>(
    tiles: &'a [TileInfo],
    trajectory: &[ViewportSample],
    latest_position: [f32; 3],
    tan_fovx: f32,
    tan_fovy: f32,
) -> Vec<ScoredLayer<'a>> {
    let mut scored: Vec<ScoredLayer<'a>> = Vec::new();

    for tile in tiles {
        let min_c = tile.bounding_box.min;
        let max_c = tile.bounding_box.max;
        let center = [
            (min_c[0] + max_c[0]) / 2.0,
            (min_c[1] + max_c[1]) / 2.0,
            (min_c[2] + max_c[2]) / 2.0,
        ];
        let dx = center[0] - latest_position[0];
        let dy = center[1] - latest_position[1];
        let dz = center[2] - latest_position[2];
        let distance = (dx * dx + dy * dy + dz * dz).sqrt();

        let visible = visible_in_window(min_c, max_c, trajectory, tan_fovx, tan_fovy);

        for layer in &tile.layers {
            scored.push(ScoredLayer {
                tile,
                layer,
                is_base: layer.dependency.is_empty(),
                distance,
                visible,
            });
        }
    }

    scored.sort_by(|a, b| {
        b.visible
            .cmp(&a.visible)
            .then(b.is_base.cmp(&a.is_base))
            .then(a.distance.partial_cmp(&b.distance).unwrap())
    });

    scored
}

pub async fn viewport_aware_scheduler(
    scene_metadata: SceneMetadata,
    mut rx_trace: UnboundedReceiver<ViewportSample>,
    mut rx_netstat: UnboundedReceiver<NetworkSample>,
    tx_req: Sender<NetworkCommand>,
    status: DownloadStatusMap,
    viewport_predictor: Box<dyn ViewportPredictor>,
    network_predictor: Box<dyn NetworkPredictor>,
    tan_fovx: f32,
    tan_fovy: f32,
    budget_factor: f64,
) {
    info!(
        "[ViewportScheduler] 啟動，decision_window={}ms, horizon={}ms, budget_factor={}",
        DECISION_WINDOW_MS, PREDICT_HORIZON_MS, budget_factor
    );

    // =========================================================
    // 冷啟動：這個 scheduler 完全依賴 viewport 預測才能決策，
    // 但第一筆 ViewportSample 要等 render thread 先渲染出一幀才會送出，
    // 而 render thread 又卡在等第一份 SceneChunk —— 形成死結。
    // 所以先無條件訂閱所有 tile 的 base layer，讓 render thread 能拿到
    // 初始資料、跑起來、送出第一筆 viewport，才能解開這個死結。
    // =========================================================
    info!("[ViewportScheduler] 冷啟動：無條件訂閱所有 tile 的 base layer...");
    for tile in &scene_metadata.tiles {
        for layer in &tile.layers {
            if layer.dependency.is_empty() {
                let sent = tx_req.send(NetworkCommand::Subscribe {
                    track_name: layer.track_name.clone(),
                    priority: 0,
                    resolution: layer.resolutions,
                    format: layer.format.clone(),
                }).await;
                if sent.is_err() {
                    info!("[ViewportScheduler] tx_req 已關閉，排程結束。");
                    return;
                }
            }
        }
    }

    info!("[ViewportScheduler] ⏳ 等待 Renderer 下載完成並開始畫第一幀...");
    let mut viewport_history: Vec<ViewportSample> = match rx_trace.recv().await {
        Some(v) => {
            info!("[ViewportScheduler] 收到 Renderer 起跑訊號！正式啟動決策視窗！");
            vec![v]
        }
        None => {
            info!("[ViewportScheduler] rx_trace 提前關閉，排程結束。");
            return;
        }
    };
    let mut network_history: Vec<NetworkSample> = Vec::new();

    let mut interval = tokio::time::interval(Duration::from_millis(DECISION_WINDOW_MS));
    let mut netstat_open = true;

    loop {
        tokio::select! {
            msg = rx_trace.recv() => {
                match msg {
                    Some(v) => {
                        viewport_history.push(v);
                        if viewport_history.len() > 60 { viewport_history.remove(0); }
                    }
                    None => {
                        info!("[ViewportScheduler] 渲染引擎已畫完所有 User Trace，準備自動關閉系統！");
                        break;
                    }
                }
            }
            msg = rx_netstat.recv(), if netstat_open => {
                match msg {
                    Some(n) => {
                        network_history.push(n);
                        if network_history.len() > 60 { network_history.remove(0); }
                    }
                    None => {
                        netstat_open = false;
                    }
                }
            }
            _ = interval.tick() => {
                if viewport_history.is_empty() {
                    continue;
                }

                let trajectory = viewport_predictor.predict_trajectory(
                    &viewport_history, PREDICT_HORIZON_MS, PREDICT_STEP_MS,
                );
                if trajectory.is_empty() {
                    continue;
                }
                let predicted_net = network_predictor.predict(&network_history);
                let latest_position = viewport_history.last().unwrap().position;

                let sorted = score_and_sort(
                    &scene_metadata.tiles, &trajectory, latest_position, tan_fovx, tan_fovy,
                );

                let budget_bytes = predicted_net.throughput_mbps * 1_000_000.0 / 8.0
                    * (DECISION_WINDOW_MS as f64 / 1000.0)
                    * budget_factor;
                let mut used_bytes = 0.0f64;
                let mut requested_count = 0usize;

                for item in sorted {
                    let key = (item.tile.tile_id.clone(), item.layer.layer_id);

                    let already_active = {
                        let st = status.lock().await;
                        st.get(&key)
                            .map(|s| matches!(s, LayerStatus::Requested | LayerStatus::Downloading | LayerStatus::Ready))
                            .unwrap_or(false)
                    };
                    if already_active {
                        continue;
                    }

                    if !item.is_base {
                        let deps_ready = {
                            let st = status.lock().await;
                            item.layer.dependency.iter().all(|dep_id| {
                                matches!(st.get(&(item.tile.tile_id.clone(), *dep_id)), Some(LayerStatus::Ready))
                            })
                        };
                        if !deps_ready {
                            continue;
                        }
                    }

                    if used_bytes + item.layer.size_bytes as f64 > budget_bytes {
                        continue;
                    }

                    let priority: u8 = if item.visible { 0 } else { 2 };
                    let sent = tx_req.send(NetworkCommand::Subscribe {
                        track_name: item.layer.track_name.clone(),
                        priority,
                        resolution: item.layer.resolutions,
                        format: item.layer.format.clone(),
                    }).await;
                    if sent.is_err() {
                        info!("[ViewportScheduler] tx_req 已關閉，排程結束。");
                        return;
                    }

                    used_bytes += item.layer.size_bytes as f64;
                    requested_count += 1;
                }

                if requested_count > 0 {
                    info!(
                        "[ViewportScheduler] 決策視窗完成：預測頻寬={:.2}Mbps, 預算={:.0}bytes, 送出{}個請求",
                        predicted_net.throughput_mbps, budget_bytes, requested_count
                    );
                }
            }
        }
    }
}
