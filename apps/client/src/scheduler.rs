use std::time::Duration;
use tokio::sync::mpsc::{Sender, UnboundedReceiver};
use tracing::info;

use crate::scene_model::{NetworkCommand, SceneMetadata, LayerStatus, DownloadStatusMap};
use crate::viewport_predictor::{ViewportPredictor, ViewportSample};
use crate::network_predictor::{NetworkPredictor, NetworkSample};
use crate::request_policy::{RequestPolicy, RequestInput};

/// Decision window constants: how often to decide, how far ahead to predict the trajectory
/// (transfer and decode take time, so a window, not a point), and its sampling step.
const DECISION_WINDOW_MS: u64 = 500;
const PREDICT_HORIZON_MS: f64 = 1000.0;
const PREDICT_STEP_MS: f64 = 200.0;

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
    policy: Box<dyn RequestPolicy>,
    initial_viewport: Option<ViewportSample>,
) {
    info!(
        "[ViewportScheduler] 啟動，decision_window={}ms, horizon={}ms, budget_factor={}",
        DECISION_WINDOW_MS, PREDICT_HORIZON_MS, budget_factor
    );

    // Cold start: the first ViewportSample is sent only after the render thread draws a frame, which waits for the first chunk.
    // Subscribing every tile's base layer unconditionally breaks that deadlock.
    info!("[ViewportScheduler] 冷啟動：無條件訂閱所有 tile 的 base layer...");
    for pick in policy.cold_start(&scene_metadata.tiles, initial_viewport.as_ref(), tan_fovx, tan_fovy) {
        let sent = tx_req.send(NetworkCommand::Subscribe {
            track_name: pick.layer.track_name.clone(),
            priority: pick.priority,
            resolution: pick.layer.resolutions,
            format: pick.layer.format.clone(),
        }).await;
        if sent.is_err() {
            info!("[ViewportScheduler] tx_req 已關閉，排程結束。");
            return;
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

                let sorted = policy.rank(&RequestInput {
                    tiles: &scene_metadata.tiles,
                    trajectory: &trajectory,
                    position: latest_position,
                    tan_fovx,
                    tan_fovy,
                });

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

                    if !item.layer.dependency.is_empty() {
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

                    let sent = tx_req.send(NetworkCommand::Subscribe {
                        track_name: item.layer.track_name.clone(),
                        priority: item.priority,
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
