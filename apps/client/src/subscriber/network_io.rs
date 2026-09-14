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

//! MOQ 協定層的請求/接收輔助函式：SUBSCRIBE、FETCH、Joining FETCH，
//! 以及等待單一 track 完整 payload 收完的小工具。`run()` 直接呼叫這些函式，
//! 不需要知道底層 control stream / data stream 的細節。

use super::stream_dispatcher::{PendingFetches, StreamRoutes, register_route};
use crate::stats::ReceptionStats;
use crate::utils::should_log;
use anyhow::Result;
use moqtail::model::common::location::Location;
use moqtail::model::common::tuple::{Tuple, TupleField};
use moqtail::model::control::constant::{FetchType, GroupOrder};
use moqtail::model::control::control_message::ControlMessage;
use moqtail::model::control::fetch::{Fetch, StandaloneFetchProps};
use moqtail::model::control::subscribe::Subscribe;
use moqtail::model::data::datagram::Datagram;
use moqtail::model::parameter::message_parameter::MessageParameter;
use moqtail::transport::connection::TransportConnection;
use moqtail::transport::control_stream_handler::ControlStreamHandler;
use moqtail::transport::data_stream_handler::{FetchRequest, RecvDataStream};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::RwLock;
use tracing::{debug, error, info};

// =========================================================
// STREAMING
// =========================================================
/// 輔助函式：等待並接收一個特定 track_alias 的完整檔案 (Multiple Chunks)
pub(super) async fn receive_single_file(
    connection: &Arc<TransportConnection>,
    expected_alias: u64,
) -> Result<(Vec<u8>, Instant)> {
    let pending_fetches = Arc::new(RwLock::new(BTreeMap::new()));
    let mut first_byte_at: Option<Instant> = None;

    info!("[Client] 等待 Publisher 開啟資料通道 (期待 track_alias={})...", expected_alias);
    loop {
        let stream = connection.accept_uni().await?;
        info!("[Client] Publisher 已開啟資料通道，準備接收資料...");

        let stream_handler = RecvDataStream::new(stream, pending_fetches.clone());
        let mut handler = &stream_handler; // 注意這裡必須加 mut

        // 用來存放把所有小塊拼起來的完整檔案
        let mut full_payload = Vec::new();

        loop {
            // 讀取這條流裡面的下一個 Object
            let (next_handler, object) = handler.next_object().await;
            match object {
                Some(obj) => {
                    if first_byte_at.is_none() {
                        first_byte_at = Some(Instant::now()); // ttfb
                    }
                    if obj.track_alias == expected_alias {
                        let chunk = obj.payload.unwrap_or_default().to_vec();
                        full_payload.extend_from_slice(&chunk); // 將積木接上去
                        // info!("[Client] 📦 收到 Chunk，目前累積檔案大小: {} bytes", full_payload.len());
                    }
                    // 更新 handler 準備收下一個 Object
                    handler = next_handler;
                }
                None => {
                    // Object 為 None 代表 Server 發送完畢並強制 Flush() 關閉通道了
                    info!("[Client] 資料通道關閉，接收完畢！");
                    if !full_payload.is_empty() {
                        return Ok((full_payload, first_byte_at.unwrap_or_else(Instant::now)));
                    } else {
                        // 如果這個通道是空的，就跳出內層迴圈，繼續等下一個通道
                        break;
                    }
                }
            }
        }
    }
}

/// Subscribe to one track on its own bidirectional request stream. Returns the
/// assigned track alias and the request-stream handler, which the caller keeps
/// alive for the subscription's lifetime.
pub(super) async fn subscribe_track(
  connection: &Arc<TransportConnection>,
  namespace: &str,
  track_name: &str,
  request_id: u64,
  subscriber_priority: u8,
  group_order: GroupOrder,
  forward: bool,
) -> Result<(u64, ControlStreamHandler)> {
  let ns = Tuple::from_utf8_path(namespace);
  info!(
    "Subscribing to track: {}/{} (request_id={}, priority={}, forward={})",
    namespace, track_name, request_id, subscriber_priority, forward
  );
  let subscribe = Subscribe::new_latest_object(
    request_id,
    ns,
    TupleField::from_utf8(track_name),
    vec![
      MessageParameter::new_subscriber_priority(subscriber_priority),
      MessageParameter::new_group_order(group_order),
      MessageParameter::new_forward(forward),
    ],
  );

  // A request opens its own bidi stream, beginning with SUBSCRIBE; the response
  // comes back on the same stream.
  let (send, recv) = connection.open_bi().await?;
  let mut request_stream = ControlStreamHandler::new(send, recv);
  request_stream
    .send(&ControlMessage::Subscribe(Box::new(subscribe)))
    .await
    .map_err(|e| anyhow::anyhow!("Failed to send SUBSCRIBE: {:?}", e))?;

  match request_stream.next_message().await {
    Ok(ControlMessage::SubscribeOk(m)) => {
      info!(
        "Subscribed: track={} track_alias={}",
        track_name, m.track_alias
      );
      Ok((m.track_alias, request_stream))
    }
    Ok(m) => anyhow::bail!("Expected SubscribeOk for {}, got {:?}", track_name, m),
    Err(e) => anyhow::bail!("Failed waiting for SubscribeOk for {}: {:?}", track_name, e),
  }
}

/// Fetch one track's full data via a standalone FETCH on its own bidirectional
/// request stream, then read the response's uni-stream(s) until closed.
/// Returns the concatenated payload bytes.
///
/// 資料流的接收完全交給 [`super::stream_dispatcher::spawn_stream_dispatcher`]（整條
/// connection 唯一一個呼叫 `accept_uni()` 的地方），這裡只負責登記 request_id、
/// 送出 FETCH，然後等 dispatcher 把組好的 payload 送過來——跟下面 `subscribe_track`
/// 的呼叫端（見 `mod.rs`）用 `register_route` 等 track_alias 是同一套機制，只是
/// key 換成 request_id。這裡如果自己呼叫 accept_uni()，會跟 dispatcher／其他併發的
/// fetch_track() 呼叫互搶 uni-stream，收到不屬於自己的 FetchHeader。
///
/// 登記一定要在送出 FETCH 控制訊息「之前」完成：FETCH_OK（bidi control stream）
/// 跟資料流（uni stream）是兩條獨立的 QUIC stream，順序不保證——尤其在併發流量大
/// （例如同時有 guard 在吃頻寬）的時候，資料流有可能比 FETCH_OK 先送達 dispatcher。
/// 如果那時候 pending_fetches 裡還沒有這個 request_id，dispatcher 會直接把這個
/// stream 判定成「查無此 request_id」丟棄，而且不會重試——這個呼叫就會永遠卡在
/// `rx_payload.recv()`，導致 shutdown 時 `active_tasks` 那個 join 永遠等不到，
/// 整個 process 掛住不會結束。
pub(super) async fn fetch_track(
    connection: &Arc<TransportConnection>,
    namespace: &str,
    track_name: &str,
    request_id: u64,
    pending_fetches: &PendingFetches,
    fetch_routes: &StreamRoutes,
) -> Result<(Vec<u8>, Instant)> {
    let ns = Tuple::from_utf8_path(namespace);
    info!(
        "Fetching track: {}/{} (request_id={})",
        namespace, track_name, request_id
    );

    let standalone_fetch_props = StandaloneFetchProps {
        track_namespace: ns,
        track_name: TupleField::from_utf8(track_name),
        start_location: Location::new(0, 0),
        end_location: Location::new(0, 0), // object=0 -> relay 視為「整個 group」，clamp 到實際 largest object
    };

    let parameters = vec![MessageParameter::new_subscriber_priority(200)];
    let fetch = Fetch::new_standalone(request_id, standalone_fetch_props, parameters);

    // 送出 FETCH 之前就先登記好 request_id / route：request_id 是我們自己選的，
    // 送出前就已經知道，不像 SUBSCRIBE 的 track_alias 要等 relay 回應才分配，
    // 所以這裡可以（也必須）提早登記，完全避免上面說的那個 race。
    pending_fetches
        .write()
        .await
        .insert(request_id, FetchRequest::new(request_id, 1, fetch.clone(), 0));
    let mut rx_payload = register_route(fetch_routes, request_id).await;

    let result: Result<(Vec<u8>, Instant)> = async {
        let (send, recv) = connection.open_bi().await?;
        let mut request_stream = ControlStreamHandler::new(send, recv);
        request_stream
            .send(&ControlMessage::Fetch(Box::new(fetch)))
            .await
            .map_err(|e| anyhow::anyhow!("Failed to send FETCH: {:?}", e))?;

        match request_stream.next_message().await {
            Ok(ControlMessage::FetchOk(m)) => {
                info!(
                    "FETCH accepted for track={}: end_location={:?}",
                    track_name, m.end_location
                );
            }
            Ok(ControlMessage::RequestError(m)) => {
                anyhow::bail!("FETCH rejected for {}: {:?}", track_name, m);
            }
            Ok(m) => anyhow::bail!("Expected FetchOk for {}, got {:?}", track_name, m),
            Err(e) => anyhow::bail!("Failed waiting for FetchOk for {}: {:?}", track_name, e),
        }

        // 這條 request stream 沒有其他用途了，但要保留住直到資料收完 ——
        // 讓 relay 知道這個 fetch 還「活著」。等收完資料再讓它自然被 drop。
        info!("[Client] 等待 Publisher/Relay 開啟 FETCH 資料通道 (track={})...", track_name);
        let payload = rx_payload.recv().await;
        let first_byte_at = Instant::now();

        drop(request_stream); // 收完資料，這時候才放掉 request stream

        match payload {
            Some(full_payload) if !full_payload.is_empty() => {
                info!("[Client] FETCH 資料通道關閉，track={} 接收完畢！", track_name);
                Ok((full_payload, first_byte_at))
            }
            Some(_) => anyhow::bail!("FETCH for {} returned no data", track_name),
            None => anyhow::bail!(
                "[Dispatcher] track={} 沒有收到任何資料 (channel 關閉)",
                track_name
            ),
        }
    }
    .await;

    // 不管上面成功、失敗、還是哪一步提早 bail 出來，登記表都要清乾淨，
    // 避免無限增長（跟 SUBSCRIBE 那邊的 stream_routes 同一套規矩）。
    pending_fetches.write().await.remove(&request_id);
    fetch_routes.lock().await.remove(&request_id);

    result
}

/// Issue a Joining FETCH referencing an existing subscription and log the
/// response (FETCH_OK when accepted, REQUEST_ERROR — e.g. INVALID_RANGE for a
/// non-forwarding subscription — when rejected).
pub(super) async fn send_joining_fetch(
  connection: &Arc<TransportConnection>,
  joining_request_id: u64,
  joining_start: u64,
  fetch_type: FetchType,
) -> Result<()> {
  let request_id = 2u64;
  let parameters = vec![MessageParameter::new_subscriber_priority(200)];
  let fetch = Fetch::new_joining(
    request_id,
    fetch_type,
    joining_request_id,
    joining_start,
    parameters,
  )
  .map_err(|e| anyhow::anyhow!("Failed to build joining FETCH: {}", e))?;

  info!(
    "Sending Joining FETCH: type={:?} joining_request_id={} joining_start={}",
    fetch_type, joining_request_id, joining_start
  );

  let (send, recv) = connection.open_bi().await?;
  let mut request_stream = ControlStreamHandler::new(send, recv);
  request_stream
    .send(&ControlMessage::Fetch(Box::new(fetch)))
    .await
    .map_err(|e| anyhow::anyhow!("Failed to send joining FETCH: {:?}", e))?;

  match request_stream.next_message().await {
    Ok(ControlMessage::FetchOk(m)) => {
      info!(
        "Joining FETCH accepted: FetchOk end_location={:?}",
        m.end_location
      );
    }
    Ok(ControlMessage::RequestError(m)) => {
      error!("Joining FETCH rejected: RequestError {:?}", m);
    }
    Ok(m) => info!("Joining FETCH response: {:?}", m),
    Err(e) => error!("Joining FETCH: error reading response: {:?}", e),
  }
  Ok(())
}

async fn receive_datagrams(
  connection: &Arc<TransportConnection>,
  track_alias: u64,
  duration: u64,
) -> Result<()> {
  info!("Listening for datagrams...");

  let connection_clone = connection.clone();
  let datagram_task = tokio::spawn(async move {
    let mut stats = ReceptionStats::new();

    loop {
      match connection_clone.receive_datagram().await {
        Ok(datagram) => {
          let mut bytes_mut = datagram.clone();

          match Datagram::deserialize(&mut bytes_mut) {
            Ok(obj) => {
              if obj.track_alias != track_alias {
                debug!(
                  "Ignoring datagram for different track_alias: {}",
                  obj.track_alias
                );
                continue;
              }

              // Sanity check
              if obj.group_id >= 10000 || obj.object_id >= 10000 {
                error!(
                  "Invalid datagram values: group={}, object={}",
                  obj.group_id, obj.object_id
                );
                stats.record_parse_error();
                continue;
              }

              let sequence_ok = stats.record_object(obj.group_id, obj.object_id);

              if should_log(stats.total_received) || !sequence_ok {
                info!(
                  "Received datagram {}: group={}, object={}, size={} bytes, elapsed={}ms, seq={}",
                  stats.total_received,
                  obj.group_id,
                  obj.object_id,
                  obj.payload.as_ref().map_or(0, |p| p.len()),
                  stats.elapsed_ms(),
                  if sequence_ok { "OK" } else { "GAP" }
                );
              } else {
                debug!(
                  "Received datagram {}: group={}, object={}, seq=OK",
                  stats.total_received, obj.group_id, obj.object_id
                );
              }
            }
            Err(e) => {
              error!("Failed to parse datagram: {:?}", e);
              stats.record_parse_error();
            }
          }
        }
        Err(e) => {
          info!("Datagram receive ended: {:?}", e);
          break;
        }
      }
    }

    stats.report();
    stats
  });

  if duration > 0 {
    tokio::time::sleep(tokio::time::Duration::from_secs(duration)).await;
    info!("Duration elapsed, closing connection...");
    connection.close(0u32, b"Done");
  }

  let stats = datagram_task.await?;
  info!(
    "Subscriber finished: received={}, errors={}, gaps={}",
    stats.total_received, stats.parse_errors, stats.sequence_gaps
  );

  Ok(())
}

async fn receive_streams(
  connection: &Arc<TransportConnection>,
  primary_alias: u64,
  extra_alias: Option<(String, u64)>,
  duration: u64,
) -> Result<()> {
  info!("Listening for incoming streams...");

  // Build a map from track_alias → label for log output
  let mut alias_to_label = std::collections::HashMap::new();
  alias_to_label.insert(primary_alias, format!("alias={primary_alias}(primary)"));
  if let Some((ref name, alias)) = extra_alias {
    alias_to_label.insert(alias, format!("alias={alias}({name})"));
  }
  let alias_to_label = Arc::new(alias_to_label);

  let pending_fetches = Arc::new(RwLock::new(BTreeMap::new()));
  let conn = connection.clone();
  let pending_fetches_clone = pending_fetches.clone();

  let stream_task = tokio::spawn(async move {
    let mut stats = ReceptionStats::new();

    loop {
      match conn.accept_uni().await {
        Ok(stream) => {
          let stream_handler = RecvDataStream::new(stream, pending_fetches_clone.clone());
          let mut handler = &stream_handler;

          loop {
            let (next_handler, object) = handler.next_object().await;
            match object {
              Some(obj) => {
                let sequence_ok = stats.record_object(obj.location.group, obj.location.object);
                let label = alias_to_label
                  .get(&obj.track_alias)
                  .map(|s| s.as_str())
                  .unwrap_or("unknown");

                if should_log(stats.total_received) || !sequence_ok {
                  info!(
                    "Received object {}: track={} group={}, object={}, seq={}",
                    stats.total_received,
                    label,
                    obj.location.group,
                    obj.location.object,
                    if sequence_ok { "OK" } else { "GAP" }
                  );
                } else {
                  debug!(
                    "Received object {}: track={} group={}, object={}",
                    stats.total_received, label, obj.location.group, obj.location.object
                  );
                }
                handler = next_handler;
              }
              None => {
                debug!("Stream closed");
                break;
              }
            }
          }
        }
        Err(e) => {
          info!("Stream accept ended: {:?}", e);
          break;
        }
      }
    }

    stats.report();
    stats
  });

  if duration > 0 {
    tokio::time::sleep(tokio::time::Duration::from_secs(duration)).await;
    info!("Duration elapsed, closing connection...");
    connection.close(0u32, b"Done");
  }

  let stats = stream_task.await?;
  info!(
    "Subscriber finished: received={}, errors={}, gaps={}",
    stats.total_received, stats.parse_errors, stats.sequence_gaps
  );

  Ok(())
}
