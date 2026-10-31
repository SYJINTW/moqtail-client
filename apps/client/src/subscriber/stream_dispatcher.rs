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

//! 單一 uni-stream dispatcher（整條 connection 只能有一個地方呼叫 `accept_uni()`），
//! 以及 LMG 家族的 layer dependency gating（任何 layer 若宣告了 dependency，必須等
//! 被依賴的 layer 也「已上傳」才能放行；沒有 dependency 的 layer 永遠直接放行）。
//!
//! 這兩件事放在同一個檔案，是因為 gating 狀態（[`TileRegistry`]）本來就是
//! dispatcher 讀出 payload 之後，決定要不要馬上送出 / 暫存的依據。

use crate::decoders::derive_lmg_gaussians;
use crate::scene_model::SceneChunk;
use moqtail::transport::connection::TransportConnection;
use moqtail::transport::data_stream_handler::{FetchRequest, HeaderInfo, RecvDataStream};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc as std_mpsc;
use tokio::sync::{Mutex as TokioMutex, RwLock};
use tokio::sync::mpsc as tokio_mpsc;
use tracing::{error, info, warn};

// =========================================================
// 通用 gating 機制：任何 layer 若宣告了 dependency，
// 必須等被依賴的 layer 也「已上傳」才能放行；沒有 dependency 的 layer 永遠直接放行。
// =========================================================
/// 一個 pending 項目，可能是已經解析好的 chunk，也可能是還缺 base mesh、
/// 需要等 dependency 到位才能真正 derive 出來的 LMG enhancement layer。
pub(super) enum PendingPayload {
    Ready(SceneChunk),
    NeedsMesh {
        metadata_bytes: Vec<u8>,
        resolution: f32,
    },
}

async fn check_pending(
    registry: &Arc<TokioMutex<TileRegistry>>,
    tx_data: &std_mpsc::Sender<SceneChunk>,
    tile_id: &str,
) {
    loop {
        // 找出這個 tile 裡，dependency 已經全部滿足的 pending layer
        let ready_key: Option<(String, u32)> = {
            let reg = registry.lock().await;
            reg.pending.iter().find_map(|((t, l), (_, deps))| {
                if t != tile_id {
                    return None;
                }
                let ok = deps.iter().all(|d| {
                    reg.uploaded_layers.get(&(t.clone(), *d)).copied().unwrap_or(false)
                });
                ok.then(|| (t.clone(), *l))
            })
        };

        let Some(key) = ready_key else { break };

        let (payload, _deps) = {
            let mut reg = registry.lock().await;
            reg.pending.remove(&key).expect("key just found under the same lock discipline")
        };

        if let Some(chunk) = resolve_payload(registry, &key.0, key.1, payload).await {
            {
                let mut reg = registry.lock().await;
                reg.uploaded_layers.insert(key.clone(), true);
            }
            let _ = tx_data.send(chunk);
            // 繼續 loop，看這次解鎖有沒有連鎖解鎖別的 layer
        }
    }
}

#[derive(Default)]
pub(super) struct TileRegistry {
    /// (tile_id, layer_id) -> 是否已經上傳成功
    uploaded_layers: HashMap<(String, u32), bool>,
    /// 存住每個 tile 的 base mesh 原始 bytes，供該 tile 的 enhancement layer 之後使用
    pub(super) base_mesh_bytes: HashMap<String, Vec<u8>>,
    /// 還在等依賴的 layer，暫存的 chunk
    pending: HashMap<(String, u32), (PendingPayload, Vec<u32>)>,
}

impl TileRegistry {
    fn dependencies_ready(&self, tile_id: &str, dependency: &[u32]) -> bool {
        dependency.iter().all(|dep_layer_id| {
            self.uploaded_layers.get(&(tile_id.to_string(), *dep_layer_id)).copied().unwrap_or(false)
        })
    }

    fn mark_uploaded(&mut self, tile_id: &str, layer_id: u32) {
        self.uploaded_layers.insert((tile_id.to_string(), layer_id), true);
    }
}

// =========================================================
// Stream Dispatcher：整條 connection 只能有一個地方呼叫 accept_uni()，
// 因為這個 API 的語意是「連線上下一個被打開的 uni-stream，不管是誰的」，
// 多個 worker 各自呼叫會互搶彼此的 stream。這裡集中 accept，
// 讀出每個 stream 完整的 payload 之後，依 track_alias 查表轉交給對應的 worker。
// =========================================================
pub(super) type StreamRoutes = Arc<TokioMutex<HashMap<u64, tokio_mpsc::UnboundedSender<Vec<u8>>>>>;
/// FETCH 專用的「目前這個 connection 上，還在等回應的 request_id」表，供
/// `RecvDataStream::new()` 驗證收到的 FetchHeader；每個 `fetch_track()` 呼叫都要
/// 在自己這裡登記，不能各自維護一份私有的表，否則 dispatcher 收到的 uni-stream
/// 有可能不是自己這份表裡認得的 request_id（就是這次要修的 race condition）。
pub(super) type PendingFetches = Arc<RwLock<BTreeMap<u64, FetchRequest>>>;

/// 註冊一個 track_alias 的接收路由，回傳的 receiver 會在對應的 uni-stream
/// 收完整份 payload 後收到一筆訊息。呼叫端負責在用完之後呼叫時自行從
/// StreamRoutes 移除，避免路由表無限增長。
pub(super) async fn register_route(
    routes: &StreamRoutes,
    alias: u64,
) -> tokio_mpsc::UnboundedReceiver<Vec<u8>> {
    let (tx, rx) = tokio_mpsc::unbounded_channel();
    let mut map = routes.lock().await;
    map.insert(alias, tx);
    rx
}

/// 依 routing key 查表，找到就送出 payload，找不到就丟棄並警告。
/// SUBSCRIBE（`routes`，key 是 track_alias）跟 FETCH（`fetch_routes`，key 是
/// request_id）共用同一套「查表 -> 送出 / 警告丟棄」邏輯，只是查的表不同。
async fn route_payload(routes: &StreamRoutes, key: u64, kind: &str, full_payload: Vec<u8>) {
    // A small file can arrive before its SUBSCRIBE_OK has been processed and the route registered
    // (seen: 25 KB, 1 object, 0.1 s early -> track lost, subscriber hung at the end). Wait for it.
    // ponytail: fixed 2 s ceiling, polling every 10 ms; a per-alias pending buffer if it ever matters.
    let mut sender = None;
    for _ in 0..200 {
        sender = {
            let map = routes.lock().await;
            map.get(&key).cloned()
        };
        if sender.is_some() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    match sender {
        Some(tx) => {
            let _ = tx.send(full_payload);
        }
        None => {
            warn!(
                "[Dispatcher] {}={} 沒有註冊路由，丟棄 {} bytes",
                kind, key, full_payload.len()
            );
        }
    }
}

/// 啟動唯一的 dispatcher task：持續 accept_uni()，讀完每個 stream 的
/// 完整 payload 後，依 stream 的類型分流：
/// - SUBSCRIBE 轉發的 Subgroup 資料流：依 object 帶的 track_alias 查 `routes`。
/// - FETCH 的回應流：依 FetchHeader 帶的 request_id 查 `fetch_routes`。
/// 兩種都查不到路由（例如已經被移除、或從未註冊）就丟棄並警告。
///
/// `pending_fetches` 是整條 connection 共用的一份表，`fetch_track()` 呼叫時
/// 會把自己的 request_id 登記進去——這裡不能像以前一樣自己生一份永遠是空的
/// local 表，否則 FetchHeader 驗證永遠找不到對應的 request_id。
pub(super) fn spawn_stream_dispatcher(
    connection: Arc<TransportConnection>,
    routes: StreamRoutes,
    pending_fetches: PendingFetches,
    fetch_routes: StreamRoutes,
    rx_bytes: Arc<AtomicU64>, // object payload bytes received on this connection (client bandwidth estimate)
) {
    tokio::spawn(async move {
        loop {
            let stream = match connection.accept_uni().await {
                Ok(s) => s,
                Err(e) => {
                    info!("[Dispatcher] accept_uni 結束: {:?}", e);
                    break;
                }
            };
            let routes_clone = routes.clone();
            let pending_fetches_clone = pending_fetches.clone();
            let fetch_routes_clone = fetch_routes.clone();
            let rx_bytes = rx_bytes.clone();
            tokio::spawn(async move {
                let stream_handler = RecvDataStream::new(stream, pending_fetches_clone);
                let mut handler = &stream_handler;
                let mut full_payload = Vec::new();
                let mut alias: Option<u64> = None;

                loop {
                    let (next_handler, object) = handler.next_object().await;
                    match object {
                        Some(obj) => {
                            alias = Some(obj.track_alias);
                            let chunk = obj.payload.unwrap_or_default().to_vec();
                            rx_bytes.fetch_add(chunk.len() as u64, Ordering::Relaxed);
                            full_payload.extend_from_slice(&chunk);
                            handler = next_handler;
                        }
                        None => break,
                    }
                }

                match handler.get_header_info().await {
                    Some(HeaderInfo::Fetch { header, .. }) => {
                        route_payload(&fetch_routes_clone, header.request_id, "request_id", full_payload).await;
                    }
                    _ => {
                        // Subgroup（一般 SUBSCRIBE 轉發），或是 stream 連 header 都還沒解出來就關閉了。
                        // 這兩種情況都退回舊的 track_alias 查表邏輯，跟以前行為一致。
                        let Some(alias) = alias else {
                            // 空 stream，沒有任何 object，沒有 track_alias 可查，直接丟棄。
                            return;
                        };
                        route_payload(&routes_clone, alias, "track_alias", full_payload).await;
                    }
                }
            });
        }
    });
}

/// 依 dependency 判斷是否放行；不放行就暫存，放行後順便檢查有沒有其他 pending 也跟著解鎖。
pub(super) async fn send_or_defer(
    registry: &Arc<TokioMutex<TileRegistry>>,
    tx_data: &std_mpsc::Sender<SceneChunk>,
    tile_id: String,
    layer_id: u32,
    dependency: Vec<u32>,
    payload: PendingPayload,
) {
    let mut reg = registry.lock().await;

    let ready = dependency
        .iter()
        .all(|dep| reg.uploaded_layers.get(&(tile_id.clone(), *dep)).copied().unwrap_or(false));

    if ready {
        drop(reg); // 先釋放鎖，避免 resolve 過程中持鎖太久
        if let Some(chunk) = resolve_payload(registry, &tile_id, layer_id, payload).await {
            reg = registry.lock().await;
            reg.uploaded_layers.insert((tile_id.clone(), layer_id), true);
            drop(reg);
            let _ = tx_data.send(chunk);
            check_pending(registry, tx_data, &tile_id).await;
        }
    } else {
        reg.pending.insert((tile_id.clone(), layer_id), (payload, dependency));
    }
}

/// 把 PendingPayload 真正轉成 SceneChunk：Ready 直接回傳，
/// NeedsMesh 則去查 base_mesh_bytes，呼叫 derive_lmg_gaussians。
async fn resolve_payload(
    registry: &Arc<TokioMutex<TileRegistry>>,
    tile_id: &str,
    layer_id: u32,
    payload: PendingPayload,
) -> Option<SceneChunk> {
    match payload {
        PendingPayload::Ready(chunk) => Some(chunk),
        PendingPayload::NeedsMesh { metadata_bytes, resolution } => {
            let mesh_bytes = {
                let reg = registry.lock().await;
                reg.base_mesh_bytes.get(tile_id).cloned()
            };
            match mesh_bytes {
                Some(mesh_bytes) => {
                    // layer_id 這裡先傳 0 佔位，實際呼叫處會在下方 check_pending 補正確值
                    derive_lmg_gaussians(&mesh_bytes, &metadata_bytes, tile_id.to_string(), layer_id, resolution)
                }
                None => {
                    error!("[LMG] tile={} 缺少 base mesh bytes，無法 derive enhancement layer", tile_id);
                    None
                }
            }
        }
    }
}
