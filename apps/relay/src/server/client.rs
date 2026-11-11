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
  message_handlers::fetch_handler::FetchStop,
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
  time::Duration,
};
use tokio::sync::Notify;
use tokio::sync::{Mutex, RwLock, mpsc, watch};
use tokio::time::Instant;
use tracing::{debug, error, info, warn};

/// Token-bucket rate limiter shared by all streams of one subscriber. Objects waiting for tokens are served
/// highest stream priority first, FIFO within a priority (MoQT: subscriber priority, then publisher priority, then
/// group order). Without this the bucket served waiters in arrival order and priorities had no effect below the cap.
#[derive(Debug)]
struct TokenBucket {
  rate_bytes_per_sec: f64,
  tokens: f64,
  last_refill: Instant,
  waiting: BTreeMap<(std::cmp::Reverse<i32>, u64), ()>,
  seq: u64,
  /// Woken when the head of `waiting` may have changed (a waiter left, a priority changed)
  changed: Arc<Notify>,
}

/// Largest burst, in seconds of rate. Was 1 s; with a `tc` cap and its 100 ms queue in front of the link, a 1 s burst
/// overflows the queue (2026-11-02: the relay pacer now runs under `tc` so that MoQ priority is enforced).
const BURST_S: f64 = 0.05;

impl TokenBucket {
  fn new(rate_kbps: u64) -> Self {
    let rate = rate_kbps as f64 * 1000.0 / 8.0; // kbps → bytes/sec
    Self {
      rate_bytes_per_sec: rate,
      tokens: rate * BURST_S,
      last_refill: Instant::now(),
      waiting: BTreeMap::new(),
      seq: 0,
      changed: Arc::new(Notify::new()),
    }
  }
}

/// Wait until `bytes` may be sent on a stream of `priority` (higher = more urgent, as QUIC stream priority).
/// `priority` is read again on every poll, so a REQUEST_UPDATE re-orders objects already waiting.
async fn consume(rl: &std::sync::Mutex<TokenBucket>, priority: impl Fn() -> i32, bytes: usize) {
  /// Removes the waiter's key if the caller's future is dropped mid-wait; a stale key at the head would block every
  /// later waiter on this connection.
  struct Waiter<'a> {
    rl: &'a std::sync::Mutex<TokenBucket>,
    key: (std::cmp::Reverse<i32>, u64),
  }
  impl Drop for Waiter<'_> {
    fn drop(&mut self) {
      if let Ok(mut b) = self.rl.lock() {
        b.waiting.remove(&self.key);
        b.changed.notify_waiters();
      }
    }
  }
  let changed = rl.lock().unwrap().changed.clone();
  let mut w = {
    let mut b = rl.lock().unwrap();
    b.seq += 1;
    let key = (std::cmp::Reverse(priority()), b.seq);
    b.waiting.insert(key, ());
    Waiter { rl, key }
  };
  loop {
    // registered before checking, so a wake-up between the check and the await is not lost
    let notified = changed.notified();
    tokio::pin!(notified);
    notified.as_mut().enable();
    let wait = {
      let mut b = rl.lock().unwrap();
      let key = &mut w.key;
      let p = priority();
      if key.0 .0 != p {
        b.waiting.remove(key);
        key.0 = std::cmp::Reverse(p);
        b.waiting.insert(*key, ());
      }
      let now = Instant::now();
      let elapsed = now.duration_since(b.last_refill).as_secs_f64();
      b.tokens = (b.tokens + elapsed * b.rate_bytes_per_sec).min(b.rate_bytes_per_sec * BURST_S);
      b.last_refill = now;
      let needed = (bytes as f64).min(b.rate_bytes_per_sec * BURST_S); // an object larger than the burst goes into debt
      if b.waiting.keys().next() == Some(key) && b.tokens >= needed {
        b.tokens -= bytes as f64;
        return; // the guard removes the key
      }
      // head waits for its deficit (re-checked every 5 ms, so a new higher-priority arrival overtakes it); others
      // sleep until the head leaves or a priority changes (re-checked every 50 ms all the same)
      (b.waiting.keys().next() == Some(key)).then(|| Duration::from_secs_f64((needed - b.tokens) / b.rate_bytes_per_sec))
    };
    match wait {
      Some(d) => tokio::time::sleep(d.min(Duration::from_millis(5))).await,
      None => {
        let _ = tokio::time::timeout(Duration::from_millis(50), notified).await;
      }
    }
  }
}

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
pub type ResponseSenderList = Vec<Arc<RwLock<ResponseSenderMap>>>;

#[derive(Debug, Clone)]
pub(crate) struct MOQTClient {
  pub connection_id: usize,
  pub transport_kind: TransportKind,
  pub connection: Arc<TransportConnection>,
  #[allow(dead_code)]
  pub client_setup: Arc<Setup>,
  pub announced_track_namespaces: Arc<RwLock<Vec<Tuple>>>, // the track namespaces the publisher announced
  pub outbound_announcements: Arc<RwLock<HashMap<Tuple, u64>>>, //Maps a Namespace to the outbound request_id we used to announce it to the client
  pub published_tracks: Arc<RwLock<HashMap<u64, FullTrackName>>>, // request_id -> track the client is publishing
  pub subscribers: Arc<RwLock<Vec<usize>>>, // the subscribers the client is subscribed to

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
  pub subscribe_requests: Arc<RwLock<BTreeMap<u64, SubscribeRequest>>>,

  pub inbound_requests: Arc<RwLock<BTreeMap<u64, PendingRequest>>>,

  // Senders for cancelling active fetch tasks, keyed by request_id.
  pub fetch_cancel_senders: Arc<RwLock<HashMap<u64, watch::Sender<FetchStop>>>>,

  // this contains the subscriptions made by the client
  pub subscriptions: TrackSubscriptionMap,

  pub switch_context: SwitchContext,

  // Optional per-connection write rate limiter. All streams of this client share
  // the same bucket so they compete for bandwidth, exercising QUIC stream priority.
  rate_limiter: Option<Arc<std::sync::Mutex<TokenBucket>>>,

  // QUIC priority of each open send stream, read by the rate limiter
  stream_priorities: Arc<std::sync::Mutex<HashMap<String, i32>>>,
}

impl MOQTClient {
  pub(crate) fn new(
    connection_id: usize,
    connection: Arc<TransportConnection>,
    client_setup: Arc<Setup>,
  ) -> Self {
    let mut send_streams = Vec::with_capacity(SEND_STREAM_PARTITION_COUNT);
    for _ in 0..SEND_STREAM_PARTITION_COUNT {
      send_streams.push(Arc::new(RwLock::new(HashMap::new())));
    }

    static CLIENTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let cfg = crate::server::config::AppConfig::load();
    let kbps = cfg.write_kbps_limit;
    let nth = CLIENTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let from_client = cfg.pace_from_client > 0.0;
    let rate_limiter = if (kbps > 0 || from_client) && nth >= cfg.write_kbps_exempt_first {
      // pacing from the client's estimate: unpaced (10 Gbit/s) until its first report, so that report measures the link
      Some(Arc::new(std::sync::Mutex::new(TokenBucket::new(if kbps > 0 { kbps } else { 10_000_000 }))))
    } else {
      None
    };

    MOQTClient {
      connection_id,
      transport_kind: connection.kind(),
      connection,
      client_setup,
      announced_track_namespaces: Arc::new(RwLock::new(Vec::new())),
      outbound_announcements: Arc::new(RwLock::new(HashMap::new())),
      published_tracks: Arc::new(RwLock::new(HashMap::new())),
      subscribers: Arc::new(RwLock::new(Vec::new())),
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
      subscribe_requests: Arc::new(RwLock::new(BTreeMap::new())),
      inbound_requests: Arc::new(RwLock::new(BTreeMap::new())),
      fetch_cancel_senders: Arc::new(RwLock::new(HashMap::new())),
      subscriptions: TrackSubscriptionMap::new(),
      switch_context: SwitchContext::new(),
      rate_limiter,
      stream_priorities: Arc::new(std::sync::Mutex::new(HashMap::new())),
    }
  }

  /// `--pace-from-client`: pace this connection at that factor x `est` (bytes/s, the client's bandwidth estimate).
  /// Returns the new rate in bytes/s, None if the connection is not paced (exempt) or the flag is off.
  pub(crate) fn pace_from_estimate(&self, est: f64) -> Option<f64> {
    let f = crate::server::config::AppConfig::load().pace_from_client;
    let rl = self.rate_limiter.as_ref().filter(|_| f > 0.0 && est.is_finite() && est > 0.0)?;
    let mut b = rl.lock().unwrap();
    let now = Instant::now();
    let elapsed = now.duration_since(b.last_refill).as_secs_f64(); // credit the time so far at the old rate
    b.tokens = (b.tokens + elapsed * b.rate_bytes_per_sec).min(b.rate_bytes_per_sec * BURST_S);
    b.last_refill = now;
    b.rate_bytes_per_sec = f * est;
    b.tokens = b.tokens.min(b.rate_bytes_per_sec * BURST_S);
    b.changed.notify_waiters();
    Some(b.rate_bytes_per_sec)
  }

  pub(crate) async fn add_announced_track_namespace(&self, track_namespace: Tuple) {
    let mut announced_track_namespaces = self.announced_track_namespaces.write().await;
    announced_track_namespaces.push(track_namespace);
  }

  pub(crate) async fn add_subscriber(&self, subscriber_id: usize) {
    let mut subscribers = self.subscribers.write().await;
    subscribers.push(subscriber_id);
  }

  pub(crate) async fn get_outbound_announce_id(&self, namespace: &Tuple) -> Option<u64> {
    let map = self.outbound_announcements.read().await;
    map.get(namespace).cloned()
  }

  pub(crate) async fn add_published_track(&self, request_id: u64, full_track_name: FullTrackName) {
    let mut published_tracks = self.published_tracks.write().await;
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
  ) -> Result<Arc<Mutex<TransportSendStream>>> {
    let send_stream = {
      let send_stream_map = self.get_stream_map(stream_id);
      let mut send_streams = send_stream_map.write().await;
      match send_streams.entry(stream_id.get_stream_id().to_string()) {
        std::collections::hash_map::Entry::Vacant(entry) => {
          let send_stream = self
            .connection
            .open_uni()
            .await
            .map_err(|e| anyhow::anyhow!("Failed to open send stream: {:?}", e))?;

          send_stream.set_priority(priority);
          self.stream_priorities.lock().unwrap().insert(stream_id.get_stream_id().to_string(), priority);
          let s = Arc::new(Mutex::new(send_stream));
          entry.insert(s.clone());
          info!(
            "open_stream | added send_stream to send streams ({}) connection_id: {}",
            stream_id, self.connection_id
          );
          s
        }
        std::collections::hash_map::Entry::Occupied(s) => {
          debug!(
            "open_stream | Send stream for {} already exists connection_id: {}",
            stream_id, self.connection_id
          );
          s.get().clone()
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

  // Just remove the stream from the stream_map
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
    if let Some(stream) = self.remove_stream_by_stream_id(stream_id).await
      && let Err(e) = stream.lock().await.reset(code)
    {
      warn!("Error resetting data stream {}: {:?}", stream_id, e);
    }
  }

  /// Re-prioritise an open send stream (REQUEST_UPDATE with a new subscriber priority).
  /// Never waits on the stream: a writer can hold it for long under the cap, so a busy
  /// stream picks the new priority up at its next write.
  pub async fn set_stream_priority(&self, stream_id: &StreamId, priority: i32) {
    let key = stream_id.get_stream_id().to_string();
    let stream = self.get_stream_map(stream_id).read().await.get(key.as_str()).cloned();
    if let Some(s) = stream {
      self.stream_priorities.lock().unwrap().insert(key, priority);
      if let Ok(st) = s.try_lock() {
        st.set_priority(priority);
      }
      if let Some(rl) = &self.rate_limiter {
        rl.lock().unwrap().changed.notify_waiters(); // objects already waiting re-read their priority
      }
    }
  }

  pub async fn write_stream_object(
    &self,
    stream_id: &StreamId,
    object_id: u64,
    object: Bytes,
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

    // Rate-limit before writing so all streams of this connection compete for
    // the shared bandwidth budget, causing QUIC buffers to fill and the QUIC
    // stream priority scheduler to choose between them.
    if let Some(rl) = &self.rate_limiter {
      let key = stream_id.get_stream_id();
      consume(rl, || self.stream_priorities.lock().unwrap().get(key.as_str()).copied().unwrap_or(0), object.len()).await;
    }

    if let Some(s) = send_stream {
      let mut stream = s.lock().await;
      if let Some(p) = self.stream_priorities.lock().unwrap().get(stream_id.get_stream_id().as_str()) {
        stream.set_priority(*p);
      }
      match stream.write_all(&object).await {
        Ok(..) => {}
        Err(e) => {
          if let TransportWriteError::ClosedOrStopped = &e {
            warn!(
              "write_stream_object | Send stream is closed or stopped ({})",
              stream_id.get_stream_id()
            );
            drop(stream);
            self.remove_stream_by_stream_id(stream_id).await;
          }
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
    }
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

#[cfg(test)]
mod priority_pacing_tests {
  use super::{TokenBucket, consume};
  use std::sync::{Arc, Mutex};

  // Bucket drained; a low-priority object waits first, a high-priority one arrives 5 ms later and must go first.
  #[tokio::test]
  async fn higher_priority_overtakes_waiting_lower() {
    let rl = Arc::new(Mutex::new(TokenBucket::new(8_000))); // 1 MB/s
    consume(&rl, || 0, 1_000_000).await; // spend the initial burst
    let order = Arc::new(Mutex::new(Vec::new()));
    let (r1, o1) = (rl.clone(), order.clone());
    let low = tokio::spawn(async move {
      consume(&r1, || 1, 100_000).await;
      o1.lock().unwrap().push("low");
    });
    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    let (r2, o2) = (rl.clone(), order.clone());
    let high = tokio::spawn(async move {
      consume(&r2, || 9, 100_000).await;
      o2.lock().unwrap().push("high");
    });
    low.await.unwrap();
    high.await.unwrap();
    assert_eq!(*order.lock().unwrap(), vec!["high", "low"]);
  }

  // Two objects wait; the later, lower one is raised above the other while waiting (REQUEST_UPDATE) and must go first.
  #[tokio::test]
  async fn raised_priority_overtakes_while_waiting() {
    use std::sync::atomic::{AtomicI32, Ordering};
    let rl = Arc::new(Mutex::new(TokenBucket::new(8_000)));
    consume(&rl, || 0, 1_000_000).await;
    let order = Arc::new(Mutex::new(Vec::new()));
    let (r1, o1) = (rl.clone(), order.clone());
    let first = tokio::spawn(async move {
      consume(&r1, || 5, 100_000).await;
      o1.lock().unwrap().push("first");
    });
    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    let prio = Arc::new(AtomicI32::new(1));
    let (r2, o2, p2) = (rl.clone(), order.clone(), prio.clone());
    let raised = tokio::spawn(async move {
      consume(&r2, || p2.load(Ordering::Relaxed), 100_000).await;
      o2.lock().unwrap().push("raised");
    });
    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    prio.store(9, Ordering::Relaxed);
    first.await.unwrap();
    raised.await.unwrap();
    assert_eq!(*order.lock().unwrap(), vec!["raised", "first"]);
  }

  // A waiter whose future is dropped (e.g. a timeout around the write) must leave the queue, or it blocks the
  // lower-priority waiters behind it forever.
  #[tokio::test]
  async fn cancelled_waiter_leaves_queue() {
    let rl = Arc::new(Mutex::new(TokenBucket::new(8_000)));
    consume(&rl, || 0, 1_000_000).await;
    let cancelled = tokio::time::timeout(std::time::Duration::from_millis(5), consume(&rl, || 9, 100_000)).await;
    assert!(cancelled.is_err());
    assert!(rl.lock().unwrap().waiting.is_empty());
    let next = tokio::time::timeout(std::time::Duration::from_secs(1), consume(&rl, || 1, 100)).await;
    assert!(next.is_ok());
  }
}
