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

//! Single uni-stream dispatcher (the only `accept_uni()` caller on the connection) and layer dependency gating:
//! a layer that declares a dependency is released only after the layers it depends on are uploaded.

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

/// A pending layer: an already parsed chunk, or an LMG enhancement layer that still needs its base mesh to derive.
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
        // Pending layer of this tile whose dependencies are all uploaded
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
            // Loop again: this unlock may release further layers
        }
    }
}

#[derive(Default)]
pub(super) struct TileRegistry {
    /// (tile_id, layer_id) -> uploaded
    uploaded_layers: HashMap<(String, u32), bool>,
    /// Base mesh bytes per tile, for its enhancement layers
    pub(super) base_mesh_bytes: HashMap<String, Vec<u8>>,
    /// Layers waiting for dependencies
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

// Several workers calling accept_uni() would steal each other's streams, so one dispatcher accepts and routes payloads by track_alias.
pub(super) type StreamRoutes = Arc<TokioMutex<HashMap<u64, tokio_mpsc::UnboundedSender<Vec<u8>>>>>;
/// Request_ids with a FETCH in flight, used by `RecvDataStream::new()` to validate FetchHeaders; every `fetch_track()` registers here.
pub(super) type PendingFetches = Arc<RwLock<BTreeMap<u64, FetchRequest>>>;

/// Register a route for a track_alias; the receiver gets the full payload of the matching uni-stream.
/// The caller removes the route when done.
pub(super) async fn register_route(
    routes: &StreamRoutes,
    alias: u64,
) -> tokio_mpsc::UnboundedReceiver<Vec<u8>> {
    let (tx, rx) = tokio_mpsc::unbounded_channel();
    let mut map = routes.lock().await;
    map.insert(alias, tx);
    rx
}

/// Look the key up in the route table and send the payload; warn and drop it when there is no route.
/// SUBSCRIBE routes by track_alias, FETCH by request_id.
async fn route_payload(routes: &StreamRoutes, key: u64, kind: &str, full_payload: Vec<u8>) {
    // A small file can arrive before its SUBSCRIBE_OK is processed and the route registered; wait for it.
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

/// Spawn the dispatcher: accept_uni() forever, read each stream's full payload, then route it:
/// - Subgroup streams (SUBSCRIBE) by the objects' track_alias in `routes`.
/// - FETCH response streams by the FetchHeader's request_id in `fetch_routes`.
/// Payloads without a route are dropped with a warning.
///
/// `pending_fetches` is shared by the whole connection; `fetch_track()` registers its request_id there.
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
                        // Subgroup stream, or one that closed before its header was parsed: route by track_alias.
                        let Some(alias) = alias else {
                            // Empty stream: no object, no track_alias.
                            return;
                        };
                        route_payload(&routes_clone, alias, "track_alias", full_payload).await;
                    }
                }
            });
        }
    });
}

/// Release the layer if its dependencies are uploaded, otherwise hold it; a release may unlock other pending layers.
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
        drop(reg); // release the lock before resolving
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

/// Turn a PendingPayload into a SceneChunk: Ready as is, NeedsMesh via derive_lmg_gaussians on the stored base mesh.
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
