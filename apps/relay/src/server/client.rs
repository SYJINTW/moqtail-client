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

pub(crate) mod switch_context;
pub(crate) mod track_subscription_map;

use crate::server::{
  client::track_subscription_map::TrackSubscriptionMap,
  message_handlers::fetch_handler::FetchControl,
  session_context::PendingRequest,
  stream_id::{StreamId, StreamType},
  utils,
};
use anyhow::Result;
#[allow(dead_code)]
use bytes::Bytes;
use moqtail::{
  model::{
    common::tuple::Tuple,
    control::{control_message::ControlMessage, setup::Setup},
    data::full_track_name::FullTrackName,
  },
  transport::{
    connection::{TransportConnection, TransportKind, TransportSendStream, TransportWriteError},
    data_stream_handler::{FetchRequest, SubscribeRequest},
  },
};
use switch_context::SwitchContext;

use std::{
  collections::{BTreeMap, HashMap, VecDeque},
  sync::Arc,
};
use tokio::sync::Notify;
use tokio::sync::{Mutex, RwLock, mpsc};
use tracing::{debug, error, info, warn};

/// Number of partitions for send stream management to reduce lock contention.
/// Each partition contains a separate HashMap protected by its own RwLock.
/// Higher values reduce contention but increase memory overhead.
/// Should be a power of 2 for optimal modulo performance.
pub const SEND_STREAM_PARTITION_COUNT: usize = 16;

pub type SendStreamMap = HashMap<String, Arc<Mutex<TransportSendStream>>>;
pub type SendStreamLock = Arc<RwLock<SendStreamMap>>;
pub type SendStreamList = Vec<SendStreamLock>;

// Per-request response channels, sharded like the send-stream map so a
// register/lookup only locks one partition.
pub type ResponseSenderMap = HashMap<u64, mpsc::UnboundedSender<ControlMessage>>;
/// Times of one REQUEST_UPDATE (epoch ms): the subscription took the priority, the send log could see it, the priority was
/// handed to quinn, which re-sorts before its next STREAM frame (the last two None without an open stream).
pub struct UpdateWaits {
  pub taken_ms: u64,
  pub seen_ms: Option<u64>,
  pub sorted_ms: Option<u64>,
}

/// A connection's requests by request id. Its std lock is held for one map operation, never across an await (the
/// guards are not Send, so the compiler refuses that) and never while taking another lock. A tokio RwLock hands a released lock to the next waiter's task, which
/// owns it until the runtime polls that task again: on a runtime busy with a fast-sending connection every request update
/// then waits one such scheduling delay per update ahead of it (tens of ms at 3,000 updates a second).
#[derive(Debug)]
pub struct RequestMap<V>(std::sync::RwLock<BTreeMap<u64, V>>);

impl<V> Default for RequestMap<V> {
  fn default() -> Self {
    Self(Default::default())
  }
}

impl<V> RequestMap<V> {
  pub fn read(&self) -> std::sync::RwLockReadGuard<'_, BTreeMap<u64, V>> {
    self.0.read().unwrap()
  }

  pub fn write(&self) -> std::sync::RwLockWriteGuard<'_, BTreeMap<u64, V>> {
    self.0.write().unwrap()
  }
}

pub type ResponseSenderList = Vec<Arc<RwLock<ResponseSenderMap>>>;

#[derive(Debug, Clone)]
pub(crate) struct MOQTClient {
  pub connection_id: usize,
  pub transport_kind: TransportKind,
  pub connection: Arc<TransportConnection>,
  #[allow(dead_code)]
  pub client_setup: Arc<Setup>,
  // std locks held for one operation, never across an await: every SUBSCRIBE reads both of every client
  // (`ClientManager`'s publisher lookup), and a tokio lock per client makes that walk wait for the runtime once per client
  pub announced_track_namespaces: Arc<std::sync::RwLock<Vec<Tuple>>>, // the track namespaces the publisher announced
  pub outbound_announcements: Arc<RwLock<HashMap<Tuple, u64>>>, //Maps a Namespace to the outbound request_id we used to announce it to the client
  pub published_tracks: Arc<std::sync::RwLock<HashMap<u64, FullTrackName>>>, // request_id -> track the client is publishing

  pub message_queue: Arc<RwLock<VecDeque<ControlMessage>>>, // the control messages the client has sent
  pub message_notify: Arc<Notify>, // notify when a new message is available
  pub send_streams: Arc<SendStreamList>,

  // Per-request response channels, keyed by the request's (downstream) request id
  // and sharded across partitions. A request stream registers its sender here so
  // responses/follow-ups produced elsewhere (e.g. a deferred SUBSCRIBE_OK fan-out)
  // are delivered onto that stream instead of the control stream.
  pub response_senders: Arc<ResponseSenderList>,

  // fetch requests that this client sent to the relay
  pub incoming_fetch_requests: Arc<RwLock<BTreeMap<u64, FetchRequest>>>,
  // fetch requests that the relay sent to this client
  pub outgoing_fetch_requests: Arc<RwLock<BTreeMap<u64, FetchRequest>>>,

  // this contains the requests made by the client and the corresponding request.
  // The key value is the original request id.
  pub subscribe_requests: Arc<RequestMap<SubscribeRequest>>,

  pub inbound_requests: Arc<RequestMap<PendingRequest>>,

  // Senders for cancelling active fetch tasks, keyed by request_id.
  pub fetch_controls: Arc<RwLock<HashMap<u64, Arc<FetchControl>>>>,

  // this contains the subscriptions made by the client
  pub subscriptions: TrackSubscriptionMap,

  pub switch_context: SwitchContext,

  // --send-log: QUIC priority of each open send stream
  stream_priorities: Arc<std::sync::Mutex<HashMap<String, i32>>>,

  // --send-log: per open send stream, keyed by MoQT stream id: track name, bytes handed to QUIC, QUIC stream id, and
  // the last read count of its bytes QUIC sent again after loss
  stream_log: StreamLog,

  // --send-log: subscriber priorities as they arrive (SUBSCRIBE, REQUEST_UPDATE), lines for update_log.csv beside it
  priority_log: Option<Arc<std::sync::Mutex<String>>>,
}

type StreamLog = Arc<std::sync::Mutex<HashMap<String, StreamEntry>>>;

#[derive(Debug)]
struct StreamEntry {
  track: Arc<str>,
  written: u64,
  quic_id: u64,
  retransmitted: u64,
}

/// Calls waiting now for a data stream's lock, which its writer holds while a write waits on the peer: [resets, priority
/// updates], over all viewers. Written to the connection log.
pub static STREAM_LOCK_WAITERS: [std::sync::atomic::AtomicUsize; 2] = [std::sync::atomic::AtomicUsize::new(0), std::sync::atomic::AtomicUsize::new(0)];

impl MOQTClient {
  pub(crate) fn new(
    connection_id: usize,
    connection: Arc<TransportConnection>,
    client_setup: Arc<Setup>,
    closed: Arc<std::sync::atomic::AtomicBool>,
  ) -> Self {
    Self::with_send_log(connection_id, connection, client_setup, closed, crate::server::config::AppConfig::load().send_log.clone())
  }

  /// `new` with the `--send-log` path given, so a test builds a client without parsing the command line.
  pub(crate) fn with_send_log(
    connection_id: usize,
    connection: Arc<TransportConnection>,
    client_setup: Arc<Setup>,
    closed: Arc<std::sync::atomic::AtomicBool>,
    send_log: Option<String>,
  ) -> Self {
    let mut send_streams = Vec::with_capacity(SEND_STREAM_PARTITION_COUNT);
    for _ in 0..SEND_STREAM_PARTITION_COUNT {
      send_streams.push(Arc::new(RwLock::new(HashMap::new())));
    }

    let stream_log: StreamLog = Default::default();
    let stream_priorities: Arc<std::sync::Mutex<HashMap<String, i32>>> = Default::default();
    let priority_log = send_log.map(|path| {
      let received: Arc<std::sync::Mutex<String>> = Default::default();
      spawn_send_log(path, connection_id, connection.clone(), stream_log.clone(), stream_priorities.clone(), received.clone(), closed);
      received
    });

    MOQTClient {
      connection_id,
      transport_kind: connection.kind(),
      connection,
      client_setup,
      announced_track_namespaces: Arc::new(std::sync::RwLock::new(Vec::new())),
      outbound_announcements: Arc::new(RwLock::new(HashMap::new())),
      published_tracks: Arc::new(std::sync::RwLock::new(HashMap::new())),
      message_queue: Arc::new(RwLock::new(VecDeque::new())),
      message_notify: Arc::new(Notify::default()),
      send_streams: Arc::new(send_streams),
      response_senders: Arc::new(
        (0..SEND_STREAM_PARTITION_COUNT)
          .map(|_| Arc::new(RwLock::new(HashMap::new())))
          .collect(),
      ),
      incoming_fetch_requests: Arc::new(RwLock::new(BTreeMap::new())),
      outgoing_fetch_requests: Arc::new(RwLock::new(BTreeMap::new())),
      subscribe_requests: Default::default(),
      inbound_requests: Default::default(),
      fetch_controls: Arc::new(RwLock::new(HashMap::new())),
      subscriptions: TrackSubscriptionMap::new(),
      switch_context: SwitchContext::new(),
      stream_priorities,
      stream_log,
      priority_log,
    }
  }

  /// --send-log: one update_log.csv row, the subscriber priority of `track` as the relay read it off its stream at
  /// `received_ms` (SUBSCRIBE or REQUEST_UPDATE); the send-log thread writes it out. The priority check judges the relay
  /// against what it had received. A REQUEST_UPDATE row also has the `UpdateWaits`, so a late update shows which wait held it.
  pub fn log_priority(&self, received_ms: u64, track: &impl std::fmt::Display, priority: u8, update: Option<UpdateWaits>) {
    if let Some(log) = &self.priority_log {
      let cell = |v: Option<u64>| v.map(|v| v.to_string()).unwrap_or_default();
      let waits = update
        .map(|w| format!(",{},{},{}", w.taken_ms, cell(w.seen_ms), cell(w.sorted_ms)))
        .unwrap_or_default();
      let row = format!("{received_ms},{},{track},{priority}{waits}\n", self.connection_id);
      log.lock().unwrap().push_str(&row);
    }
  }

  pub(crate) fn add_announced_track_namespace(&self, track_namespace: Tuple) {
    let mut announced_track_namespaces = self.announced_track_namespaces.write().unwrap();
    announced_track_namespaces.push(track_namespace);
  }

  pub(crate) async fn get_outbound_announce_id(&self, namespace: &Tuple) -> Option<u64> {
    let map = self.outbound_announcements.read().await;
    map.get(namespace).cloned()
  }

  pub(crate) fn add_published_track(&self, request_id: u64, full_track_name: FullTrackName) {
    let mut published_tracks = self.published_tracks.write().unwrap();
    published_tracks.insert(request_id, full_track_name);
  }

  /// Get the next control message from the queue.
  /// This function will block until a message is available and will return the message.
  pub(crate) async fn wait_for_next_message(&self) -> ControlMessage {
    loop {
      // Acquire the lock and check if there's a message
      let mut message_queue = self.message_queue.write().await;
      if let Some(message) = message_queue.pop_front() {
        return message;
      }
      // Drop the lock before waiting
      drop(message_queue);
      // TODO: what happens when the client disconnects?
      self.message_notify.notified().await;
    }
  }

  // Also, update queue_message to notify:
  pub(crate) async fn queue_message(&self, control_message: ControlMessage) {
    let mut message_queue = self.message_queue.write().await;
    message_queue.push_back(control_message);
    self.message_notify.notify_one();
  }

  /// The response-sender shard for a request id (sequential ids spread evenly).
  fn response_partition(&self, request_id: u64) -> usize {
    (request_id % self.response_senders.len() as u64) as usize
  }

  /// Register a request stream's response channel under its request id.
  pub(crate) async fn register_response_sender(
    &self,
    request_id: u64,
    tx: mpsc::UnboundedSender<ControlMessage>,
  ) {
    let idx = self.response_partition(request_id);
    self.response_senders[idx]
      .write()
      .await
      .insert(request_id, tx);
  }

  /// Remove a request stream's response channel (on stream close).
  pub(crate) async fn unregister_response_sender(&self, request_id: u64) {
    let idx = self.response_partition(request_id);
    self.response_senders[idx].write().await.remove(&request_id);
  }

  /// Deliver a message onto the request stream registered for `request_id`.
  /// Returns true if a request stream was registered and accepted it; false
  /// otherwise (the caller may fall back to the control-stream queue).
  pub(crate) async fn send_response(&self, request_id: u64, message: ControlMessage) -> bool {
    let idx = self.response_partition(request_id);
    let senders = self.response_senders[idx].read().await;
    match senders.get(&request_id) {
      Some(tx) => tx.send(message).is_ok(),
      None => false,
    }
  }

  /// Calculate the partition index for stream distribution across buckets.
  /// This method implements a load balancing strategy to distribute streams
  /// across multiple stream buckets to improve performance and reduce contention.
  fn get_partition_index(&self, stream_id: &StreamId) -> usize {
    let value = match stream_id.stream_type {
      StreamType::Fetch => {
        // Use a simple hash combining relay_track_id and fetch_request_id
        stream_id
          .relay_track_id
          .wrapping_add(stream_id.fetch_request_id.unwrap_or(0).wrapping_mul(13))
      }
      StreamType::Subgroup => {
        // Better distribution using prime number multipliers
        stream_id
          .relay_track_id
          .wrapping_add(stream_id.group_id.unwrap_or(0).wrapping_mul(17))
          .wrapping_add(stream_id.subgroup_id.unwrap_or(0).wrapping_mul(31))
      }
    };

    // Convert to bytes for fnv_hash function
    let value_bytes = value.to_le_bytes();
    (utils::fnv_hash(&value_bytes) % SEND_STREAM_PARTITION_COUNT as u64) as usize
  }

  fn get_stream_map(
    &self,
    stream_id: &StreamId,
  ) -> Arc<RwLock<HashMap<String, Arc<Mutex<TransportSendStream>>>>> {
    let partition_index = self.get_partition_index(stream_id);
    debug!(
      "get_stream_map | stream_id: {} partition_index: {}",
      stream_id, partition_index
    );
    self.send_streams[partition_index].clone()
  }

  pub async fn get_stream(&self, stream_id: &StreamId) -> Option<Arc<Mutex<TransportSendStream>>> {
    let send_stream_map = self.get_stream_map(stream_id);
    let send_streams = send_stream_map.read().await;
    let send_stream = send_streams.get(stream_id.get_stream_id().as_str());
    send_stream.cloned()
  }

  pub async fn open_stream(
    &self,
    stream_id: &StreamId,
    header_payload: Bytes,
    priority: i32, // Priority for the stream
    track: Option<String>, // --send-log: the track the stream carries
  ) -> Result<Arc<Mutex<TransportSendStream>>> {
    let key = stream_id.get_stream_id().to_string();
    let send_stream_map = self.get_stream_map(stream_id);
    let existing = send_stream_map.read().await.get(&key).cloned();
    let send_stream = match existing {
      Some(s) => {
        debug!(
          "open_stream | Send stream for {} already exists connection_id: {}",
          stream_id, self.connection_id
        );
        s
      }
      None => {
        // The table is not locked while the viewer makes room for one more stream: a viewer at its limit of streams (a browser
        // allows about 100 at once, a scene has hundreds of tiles) held the lock for good here, and none of the streams it
        // already had was written again
        let mut send_stream = self
          .connection
          .open_uni()
          .await
          .map_err(|e| anyhow::anyhow!("Failed to open send stream: {:?}", e))?;
        send_stream.set_priority(priority);
        // another task may have opened the same stream meanwhile (a subscription set to forward again while its group
        // arrives): that one stays, this one is dropped without a header
        match send_stream_map.write().await.entry(key.clone()) {
          std::collections::hash_map::Entry::Occupied(entered) => {
            let _ = send_stream.reset(moqtail::model::error::StreamResetCode::Cancelled.to_u64());
            return Ok(entered.get().clone());
          }
          std::collections::hash_map::Entry::Vacant(entry) => {
            self.stream_priorities.lock().unwrap().insert(key.clone(), priority);
            if let Some(track) = track {
              let log = StreamEntry { track: track.into(), written: 0, quic_id: send_stream.quic_id(), retransmitted: 0 };
              self.stream_log.lock().unwrap().insert(key, log);
            }
            info!(
              "open_stream | added send_stream to send streams ({}) connection_id: {}",
              stream_id, self.connection_id
            );
            entry.insert(Arc::new(Mutex::new(send_stream))).clone()
          }
        }
      }
    };

    debug!(
      "open_stream |  writing to stream ({}) connection_id: {}",
      stream_id, self.connection_id
    );

    // Write the header payload to the stream
    match send_stream.lock().await.write_all(&header_payload).await {
      Ok(..) => {
        debug!(
          "open_stream |  wrote to stream ({}) connection_id: {}",
          stream_id, self.connection_id
        );
      }
      Err(e) => {
        error!(
          "open_stream |  Failed to write header payload to send stream ({}) connection_id: {}",
          stream_id, self.connection_id
        );

        self.remove_stream_by_stream_id(stream_id).await;

        return Err(anyhow::anyhow!(
          "Failed to write header payload to send stream ({}): {:?} connection_id: {}",
          stream_id,
          self.connection_id,
          e
        ));
      }
    };

    Ok(send_stream.clone())
  }

  // Remove the stream from the map and finish it
  // if the stream is found, return true, else false
  pub async fn close_stream(&self, stream_id: &StreamId) -> Result<bool> {
    let stream = self.remove_stream_by_stream_id(stream_id).await;

    if let Some(send_stream) = stream {
      // gracefully close the stream
      let mut stream = send_stream.lock().await;

      // gracefully close the stream
      // No new data may be written after calling this method.
      // Completes when the peer has acknowledged all sent data, retransmitting data as needed.
      stream
        .finish()
        .await
        .map_err(|e| {
          error!(
            "close_stream | Failed to finish send stream ({}): {:?} connection_id: {}",
            stream_id, e, self.connection_id
          );
          anyhow::anyhow!("Failed to finish send stream ({}): {:?}", stream_id, e)
        })
        .map(|_| true)
    } else {
      // it is possible that no stream was created for this stream id
      // because the subscription can be in no forwarding state
      debug!(
        "close_stream | Send stream not found for {} connection_id: {}",
        stream_id, self.connection_id
      );
      Ok(false)
    }
  }

  // Remove the stream from the stream map, with its priority. Its send-log row stays until QUIC has dropped the stream,
  // so the data QUIC still resends after `finish` is logged.
  // The caller finishes the stream and calls this to remove it from the map
  pub async fn remove_stream_by_stream_id(
    &self,
    stream_id: &StreamId,
  ) -> Option<Arc<Mutex<TransportSendStream>>> {
    let send_stream_map = self.get_stream_map(stream_id);
    let mut send_streams = send_stream_map.write().await;
    self.stream_priorities.lock().unwrap().remove(stream_id.get_stream_id().as_str());
    send_streams.remove(stream_id.get_stream_id().as_str())
  }

  /// Reset a data stream with an application error code (QUIC RESET_STREAM) and
  /// drop it from the send-stream map.
  pub async fn reset_stream(&self, stream_id: &StreamId, code: u64) {
    if let Some(stream) = self.remove_stream_by_stream_id(stream_id).await {
      STREAM_LOCK_WAITERS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
      let mut stream = stream.lock().await;
      STREAM_LOCK_WAITERS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
      // quinn has already reset a stream the peer stopped (STOP_SENDING): nothing left to do
      match stream.reset(code) {
        Ok(()) | Err(TransportWriteError::ClosedOrStopped) => {}
        Err(e) => warn!("Error resetting data stream {}: {:?}", stream_id, e),
      }
    }
  }

  /// Re-prioritise an open send stream (REQUEST_UPDATE with a new subscriber priority): handed to quinn, which re-sorts
  /// the data queued on the stream before its next STREAM frame, once the stream's lost data, sent first, is out.
  /// Returns when the send log could see the new priority (epoch ms); None without an open stream.
  /// `key` is `stream_id.get_stream_id()`, kept by the caller so an update formats and allocates nothing per stream.
  pub async fn set_stream_priority(&self, stream_id: &StreamId, key: &str, priority: i32) -> Option<u64> {
    let s = self.get_stream_map(stream_id).read().await.get(key).cloned()?;
    // no insert: a missing entry is a stream `remove_stream_by_stream_id` just removed, and would never leave again
    if let Some(p) = self.stream_priorities.lock().unwrap().get_mut(key) {
      *p = priority;
    }
    let seen_ms = moqtail::log::epoch_ms();
    STREAM_LOCK_WAITERS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let s = s.lock().await;
    STREAM_LOCK_WAITERS[1].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    s.set_priority(priority);
    Some(seen_ms)
  }

  /// Writes `head` then `payload` to the stream. The payload buffer is handed to QUIC as it is, so every subscriber
  /// of a track shares the one copy the relay holds.
  pub async fn write_stream_object_parts(
    &self,
    stream_id: &StreamId,
    object_id: u64,
    head: Bytes,
    payload: Option<Bytes>,
    the_stream: Option<Arc<Mutex<TransportSendStream>>>,
  ) -> Result<(), anyhow::Error> {
    debug!(
      "write_stream_object | Writing object to stream ({} - {}) connection_id: {}",
      object_id, stream_id, self.connection_id
    );

    let send_stream = {
      if let Some(send_stream) = the_stream {
        Some(send_stream)
      } else {
        let stream_map = self.get_stream_map(stream_id);
        let send_streams = stream_map.read().await;
        send_streams
          .get(stream_id.get_stream_id().as_str())
          .cloned()
      }
    };

    if let Some(s) = send_stream {
      let mut stream = s.lock().await;
      let n_bytes = (head.len() + payload.as_ref().map_or(0, Bytes::len)) as u64;
      let mut written = stream.write_all_bytes(head).await;
      if let (Ok(()), Some(payload)) = (&written, payload) {
        written = stream.write_all_bytes(payload).await;
      }
      match written {
        Ok(..) => {
          if let Some(e) = self.stream_log.lock().unwrap().get_mut(stream_id.get_stream_id().as_str()) {
            e.written += n_bytes;
          }
        }
        // A stream that refused a write takes no more: stopped by the peer, or (WebTransport maps quinn's ClosedStream to
        // Other) closed once quinn's own reset of a stopped stream was acknowledged. Left in the map, every later object
        // and priority update of the subgroup would go to it.
        Err(e) => {
          warn!("write_stream_object | Send stream refused a write ({}): {e}", stream_id.get_stream_id());
          drop(stream);
          self.remove_stream_by_stream_id(stream_id).await;
        }
      };
      Ok(())
    } else {
      warn!(
        "write_stream_object | Send stream not found for {} connection_id: {}",
        stream_id, self.connection_id
      );
      // This is not an error. The stream already started, wait for the next group...
      // Err(anyhow::anyhow!("Send stream not found ({})", stream_id))
      Ok(())
    }
  }

  pub async fn write_datagram_object(&self, object: Bytes) -> Result<(), anyhow::Error> {
    debug!(
      "write_datagram_object | Writing datagram object connection_id: {}",
      self.connection_id
    );

    // Write the object payload directly to the connection as a datagram
    self.connection.send_datagram(object)?;
    Ok(())
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::server::stream_id::{StreamId, StreamType};
  use std::time::{Duration, Instant};

  /// Test helper struct that exposes the partition logic for testing
  struct PartitionTester;

  impl PartitionTester {
    /// Expose the partition index calculation logic for testing
    /// This replicates the logic from MOQTClient::get_partition_index
    fn get_partition_index(stream_id: &StreamId) -> usize {
      let value = match stream_id.stream_type {
        StreamType::Fetch => {
          // Use a simple hash combining relay_track_id and fetch_request_id
          stream_id
            .relay_track_id
            .wrapping_add(stream_id.fetch_request_id.unwrap_or(0).wrapping_mul(13))
        }
        StreamType::Subgroup => {
          // Better distribution using prime number multipliers
          stream_id
            .relay_track_id
            .wrapping_add(stream_id.group_id.unwrap_or(0).wrapping_mul(17))
            .wrapping_add(stream_id.subgroup_id.unwrap_or(0).wrapping_mul(31))
        }
      };

      // Convert to bytes for fnv_hash function
      let value_bytes = value.to_le_bytes();
      (utils::fnv_hash(&value_bytes) % SEND_STREAM_PARTITION_COUNT as u64) as usize
    }
  }

  /// Helper function to create a Fetch stream ID
  fn create_fetch_stream_id(relay_track_id: u64, fetch_request_id: u64) -> StreamId {
    StreamId {
      stream_type: StreamType::Fetch,
      relay_track_id,
      group_id: None,
      subgroup_id: None,
      fetch_request_id: Some(fetch_request_id),
      subscriber_request_id: None,
    }
  }

  /// Helper function to create a Subgroup stream ID
  fn create_subgroup_stream_id(
    relay_track_id: u64,
    group_id: Option<u64>,
    subgroup_id: Option<u64>,
  ) -> StreamId {
    StreamId {
      stream_type: StreamType::Subgroup,
      relay_track_id,
      group_id,
      subgroup_id,
      fetch_request_id: None,
      subscriber_request_id: None,
    }
  }

  /// Longest wait of a request update's three lock takes (read, write, write: `MessageHandler::handle`,
  /// `handle_request_update`) while 100 viewer tracks update at about 3,000 a second beside 256 tasks that keep the
  /// runtime's four workers busy like a fast-sending connection's per-stream tasks. Each track updates its own request id in place, holding the guard about 20 us like the real sites' work under it.
  async fn longest_update_wait<F: Future<Output = ()> + Send + 'static>(take: impl Fn(u64) -> F + Send + Sync + 'static) -> Duration {
    let take = Arc::new(take);
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let senders: Vec<_> = (0..256)
      .map(|_| {
        let stop = stop.clone();
        tokio::spawn(async move {
          while !stop.load(std::sync::atomic::Ordering::Relaxed) {
            let t = Instant::now();
            while t.elapsed() < Duration::from_micros(200) {}
            tokio::task::yield_now().await;
          }
        })
      })
      .collect();
    let updaters: Vec<_> = (0..100u64)
      .map(|track| {
        let take = take.clone();
        tokio::spawn(async move {
          let mut longest = Duration::ZERO;
          for _ in 0..100 {
            let t = Instant::now();
            take(track).await;
            longest = longest.max(t.elapsed());
            tokio::time::sleep(Duration::from_millis(30)).await;
          }
          longest
        })
      })
      .collect();
    let mut longest = Duration::ZERO;
    for u in updaters {
      longest = longest.max(u.await.unwrap());
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    for s in senders {
      s.await.unwrap();
    }
    longest
  }

  fn hold_guard() {
    let t = Instant::now();
    while t.elapsed() < Duration::from_micros(20) {}
  }

  const UPDATE_WAIT_LIMIT: Duration = Duration::from_millis(10);

  #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
  async fn request_updates_do_not_wait_for_the_runtime() {
    let map: Arc<RequestMap<u8>> = Default::default();
    let longest = longest_update_wait(move |id| {
      let map = map.clone();
      async move {
        let guard = map.read();
        let _ = guard.get(&id);
        hold_guard();
        drop(guard);
        let mut guard = map.write();
        guard.insert(id, 0);
        hold_guard();
        drop(guard);
        let mut guard = map.write();
        guard.insert(id, 1);
        hold_guard();
      }
    })
    .await;
    assert!(longest < UPDATE_WAIT_LIMIT, "longest update wait {longest:?}");
  }

  /// The tokio RwLock the maps had, same load: its waits exceed the bound (run with --ignored; fails by design).
  #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
  #[ignore]
  async fn old_tokio_lock_made_request_updates_wait() {
    let map: Arc<RwLock<BTreeMap<u64, u8>>> = Default::default();
    let longest = longest_update_wait(move |id| {
      let map = map.clone();
      async move {
        let guard = map.read().await;
        let _ = guard.get(&id);
        hold_guard();
        drop(guard);
        let mut guard = map.write().await;
        guard.insert(id, 0);
        hold_guard();
        drop(guard);
        let mut guard = map.write().await;
        guard.insert(id, 1);
        hold_guard();
      }
    })
    .await;
    assert!(longest < UPDATE_WAIT_LIMIT, "longest update wait {longest:?}");
  }

  #[test]
  fn test_get_partition_index_fetch_streams() {
    // Test basic fetch stream partitioning
    let stream_id1 = create_fetch_stream_id(100, 1);
    let partition1 = PartitionTester::get_partition_index(&stream_id1);
    assert!(
      partition1 < SEND_STREAM_PARTITION_COUNT,
      "Partition index should be within bounds"
    );

    let stream_id2 = create_fetch_stream_id(100, 2);
    let partition2 = PartitionTester::get_partition_index(&stream_id2);
    assert!(
      partition2 < SEND_STREAM_PARTITION_COUNT,
      "Partition index should be within bounds"
    );

    // Different fetch request IDs should potentially give different partitions
    // (though not guaranteed due to hash collisions)
    let stream_id3 = create_fetch_stream_id(100, 1000);
    let partition3 = PartitionTester::get_partition_index(&stream_id3);
    assert!(
      partition3 < SEND_STREAM_PARTITION_COUNT,
      "Partition index should be within bounds"
    );
  }

  #[test]
  fn test_get_partition_index_fetch_streams_consistency() {
    // Test that the same inputs always produce the same output
    let stream_id = create_fetch_stream_id(42, 123);
    let partition1 = PartitionTester::get_partition_index(&stream_id);
    let partition2 = PartitionTester::get_partition_index(&stream_id);
    assert_eq!(
      partition1, partition2,
      "Same input should always produce same partition"
    );
  }

  #[test]
  fn test_get_partition_index_fetch_streams_edge_cases() {
    // Test with fetch_request_id = None (should default to 0)
    let mut stream_id = create_fetch_stream_id(100, 1);
    stream_id.fetch_request_id = None;
    let partition = PartitionTester::get_partition_index(&stream_id);
    assert!(
      partition < SEND_STREAM_PARTITION_COUNT,
      "Partition index should be within bounds"
    );

    // Test with large values
    let stream_id_large = create_fetch_stream_id(u64::MAX, u64::MAX);
    let partition_large = PartitionTester::get_partition_index(&stream_id_large);
    assert!(
      partition_large < SEND_STREAM_PARTITION_COUNT,
      "Partition index should be within bounds for large values"
    );

    // Test with zero values
    let stream_id_zero = create_fetch_stream_id(0, 0);
    let partition_zero = PartitionTester::get_partition_index(&stream_id_zero);
    assert!(
      partition_zero < SEND_STREAM_PARTITION_COUNT,
      "Partition index should be within bounds for zero values"
    );
  }

  #[test]
  fn test_get_partition_index_subgroup_streams() {
    // Test basic subgroup stream partitioning
    let stream_id1 = create_subgroup_stream_id(100, Some(1), Some(1));
    let partition1 = PartitionTester::get_partition_index(&stream_id1);
    assert!(
      partition1 < SEND_STREAM_PARTITION_COUNT,
      "Partition index should be within bounds"
    );

    let stream_id2 = create_subgroup_stream_id(100, Some(2), Some(1));
    let partition2 = PartitionTester::get_partition_index(&stream_id2);
    assert!(
      partition2 < SEND_STREAM_PARTITION_COUNT,
      "Partition index should be within bounds"
    );

    let stream_id3 = create_subgroup_stream_id(200, Some(1), Some(1));
    let partition3 = PartitionTester::get_partition_index(&stream_id3);
    assert!(
      partition3 < SEND_STREAM_PARTITION_COUNT,
      "Partition index should be within bounds"
    );
  }

  #[test]
  fn test_get_partition_index_subgroup_streams_consistency() {
    // Test that the same inputs always produce the same output
    let stream_id = create_subgroup_stream_id(42, Some(7), Some(13));
    let partition1 = PartitionTester::get_partition_index(&stream_id);
    let partition2 = PartitionTester::get_partition_index(&stream_id);
    assert_eq!(
      partition1, partition2,
      "Same input should always produce same partition"
    );
  }

  #[test]
  fn test_get_partition_index_subgroup_streams_none_values() {
    // Test with None group_id and subgroup_id (should default to 0)
    let stream_id1 = create_subgroup_stream_id(100, None, None);
    let partition1 = PartitionTester::get_partition_index(&stream_id1);
    assert!(
      partition1 < SEND_STREAM_PARTITION_COUNT,
      "Partition index should be within bounds"
    );

    // Test with Some group_id and None subgroup_id
    let stream_id2 = create_subgroup_stream_id(100, Some(5), None);
    let partition2 = PartitionTester::get_partition_index(&stream_id2);
    assert!(
      partition2 < SEND_STREAM_PARTITION_COUNT,
      "Partition index should be within bounds"
    );

    // Test with None group_id and Some subgroup_id
    let stream_id3 = create_subgroup_stream_id(100, None, Some(3));
    let partition3 = PartitionTester::get_partition_index(&stream_id3);
    assert!(
      partition3 < SEND_STREAM_PARTITION_COUNT,
      "Partition index should be within bounds"
    );
  }

  #[test]
  fn test_get_partition_index_subgroup_streams_large_values() {
    // Test with large values to ensure no overflow
    let stream_id_large = create_subgroup_stream_id(u64::MAX, Some(u64::MAX), Some(u64::MAX));
    let partition_large = PartitionTester::get_partition_index(&stream_id_large);
    assert!(
      partition_large < SEND_STREAM_PARTITION_COUNT,
      "Partition index should be within bounds for large values"
    );

    // Test with values that might cause overflow in naive implementations
    let stream_id_overflow =
      create_subgroup_stream_id(u64::MAX / 2, Some(u64::MAX / 3), Some(u64::MAX / 5));
    let partition_overflow = PartitionTester::get_partition_index(&stream_id_overflow);
    assert!(
      partition_overflow < SEND_STREAM_PARTITION_COUNT,
      "Partition index should be within bounds for overflow-prone values"
    );
  }

  #[test]
  fn test_get_partition_index_distribution_quality() {
    let mut distribution = [0; SEND_STREAM_PARTITION_COUNT];
    let test_count = 1000usize;

    // Test distribution quality for fetch streams
    for i in 0..test_count {
      let stream_id = create_fetch_stream_id((i % 10) as u64, i as u64);
      let partition = PartitionTester::get_partition_index(&stream_id);
      distribution[partition] += 1;
    }

    // Check that distribution is reasonably even (no partition should be empty or overly full)
    let expected_per_partition = test_count / SEND_STREAM_PARTITION_COUNT;
    let tolerance = expected_per_partition / 2; // Allow 50% deviation

    for (i, &count) in distribution.iter().enumerate() {
      assert!(
        count > 0,
        "Partition {} should have at least one entry for good distribution",
        i
      );
      assert!(
        count < expected_per_partition + tolerance,
        "Partition {} has too many entries ({}), expected around {}",
        i,
        count,
        expected_per_partition
      );
      // print the distribution
      println!("Partition {}: {}", i, count);
    }
  }

  #[test]
  fn test_get_partition_index_subgroup_distribution_quality() {
    let mut distribution = [0; SEND_STREAM_PARTITION_COUNT];
    let test_count = 1000usize;

    // Test distribution quality for subgroup streams
    for i in 0..test_count {
      let stream_id = create_subgroup_stream_id(
        (i % 10) as u64,       // track_alias
        Some((i / 10) as u64), // group_id
        Some((i % 5) as u64),  // subgroup_id
      );
      let partition = PartitionTester::get_partition_index(&stream_id);
      distribution[partition] += 1;
    }

    // Check that distribution is reasonably even
    let expected_per_partition = test_count / SEND_STREAM_PARTITION_COUNT;
    let tolerance = expected_per_partition / 2; // Allow 50% deviation

    for (i, &count) in distribution.iter().enumerate() {
      assert!(
        count > 0,
        "Partition {} should have at least one entry for good distribution",
        i
      );
      assert!(
        count < expected_per_partition + tolerance,
        "Partition {} has too many entries ({}), expected around {}",
        i,
        count,
        expected_per_partition
      );
      // print out the distribution
      println!("Partition {}: {}", i, count);
    }
  }

  #[test]
  fn test_get_partition_index_different_stream_types() {
    // Test that fetch and subgroup streams with similar parameters can have different partitions
    let fetch_stream = create_fetch_stream_id(100, 50);
    let subgroup_stream = create_subgroup_stream_id(100, Some(50), Some(0));

    let fetch_partition = PartitionTester::get_partition_index(&fetch_stream);
    let subgroup_partition = PartitionTester::get_partition_index(&subgroup_stream);

    // Both should be within bounds
    assert!(fetch_partition < SEND_STREAM_PARTITION_COUNT);
    assert!(subgroup_partition < SEND_STREAM_PARTITION_COUNT);

    // They should potentially be different (though not guaranteed due to hashing)
    // This test mainly ensures both algorithms work correctly
  }

  #[test]
  fn test_get_partition_index_deterministic() {
    let test_cases = vec![
      create_fetch_stream_id(42, 123),
      create_subgroup_stream_id(42, Some(123), Some(456)),
      create_subgroup_stream_id(0, None, None),
      create_fetch_stream_id(u64::MAX, 0),
    ];

    for stream_id in test_cases {
      let partition1 = PartitionTester::get_partition_index(&stream_id);
      let partition2 = PartitionTester::get_partition_index(&stream_id);
      assert_eq!(
        partition1, partition2,
        "Multiple calls should produce same partition for same stream_id"
      );
    }
  }
}

fn spawn_send_log(
  path: String,
  connection_id: usize,
  connection: Arc<TransportConnection>,
  streams: StreamLog,
  priorities: Arc<std::sync::Mutex<HashMap<String, i32>>>,
  received: Arc<std::sync::Mutex<String>>,
  closed: Arc<std::sync::atomic::AtomicBool>,
) {
  // A thread of its own, not a runtime task, and no lock held while writing: a write that waits for the disk stalls
  // only this log, never REQUEST_UPDATE (which takes `priorities`). Ends with the connection, as conn_log does.
  std::thread::spawn(move || {
    let received_path = std::path::Path::new(&path).with_file_name("update_log.csv");
    let open = |p: &std::path::Path| std::fs::OpenOptions::new().create(true).append(true).open(p);
    let (mut file, mut received_file) = match (open(std::path::Path::new(&path)), open(&received_path)) {
      (Ok(f), Ok(r)) => (f, r),
      (Err(e), _) | (_, Err(e)) => {
        warn!("send log of connection {connection_id} off: {e} ({path}, {})", received_path.display());
        return;
      }
    };
    // Kept across ticks. The counters are copied under the maps' locks and formatted after them: the runtime workers
    // take those locks on every object write and REQUEST_UPDATE.
    let (mut ids, mut listed, mut rows, mut out) = (Vec::new(), HashMap::new(), Vec::new(), String::new());
    while !closed.load(std::sync::atomic::Ordering::Relaxed) {
      std::thread::sleep(std::time::Duration::from_millis(50));
      ids.clear();
      ids.extend(streams.lock().unwrap().values().map(|e| e.quic_id));
      // Without the maps: it takes quinn's connection lock.
      listed.clear();
      listed.extend(ids.iter().copied().zip(connection.retransmitted_bytes(&ids)));
      rows.clear();
      let ms;
      {
        let priorities = priorities.lock().unwrap();
        let mut streams = streams.lock().unwrap();
        // The sample's time is read under the priorities' lock, so no priority set after it is in the sample
        // (edge/check_priority.py compares a sample with the updates received by its time). Stamped before the quinn
        // call above, which waits for the connection's lock, at times over 10 ms, a sample showed later priorities.
        ms = moqtail::log::epoch_ms();
        // A row's last sample is the one before QUIC no longer lists its stream, so that sample repeats the last count.
        // A stream opened since `ids` was read is read the next tick.
        streams.retain(|key, e| {
          let now = listed.get(&e.quic_id).copied();
          e.retransmitted = now.flatten().unwrap_or(e.retransmitted);
          rows.push((e.track.clone(), priorities.get(key).copied().unwrap_or(0), e.written, e.retransmitted));
          now != Some(None)
        });
      }
      out.clear();
      for (track, priority, written, retransmitted) in &rows {
        let _ = std::fmt::Write::write_fmt(&mut out, format_args!("{ms},{connection_id},{track},{priority},{written},{retransmitted}\n"));
      }
      let _ = std::io::Write::write_all(&mut file, out.as_bytes());
      let lines = std::mem::take(&mut *received.lock().unwrap());
      let _ = std::io::Write::write_all(&mut received_file, lines.as_bytes());
    }
  });
}
