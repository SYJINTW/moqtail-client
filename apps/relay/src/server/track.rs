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

use super::track_cache::TrackCache;
use crate::server::config::AppConfig;
use crate::server::object_logger::ObjectLogger;
use crate::server::stream_id::StreamId;
use crate::server::subscription::Subscription;
use crate::server::subscription_manager::{AddRefused, RetiredSubscription, SubscriptionManager};
use crate::server::utils;
use crate::server::{client::MOQTClient, subscription::SubscriptionOrigin};
use anyhow::Result;
use moqtail::model::common::location::Location;
use moqtail::model::common::reason_phrase::ReasonPhrase;
use moqtail::model::control::constant::PublishDoneStatusCode;
use moqtail::model::data::datagram::Datagram;
use moqtail::model::data::full_track_name::FullTrackName;
use moqtail::model::data::object::Object;
use moqtail::model::error::RequestErrorCode;
use moqtail::model::parameter::message_parameter::MessageParameter;
use moqtail::model::property::track_property::TrackProperty;
use moqtail::transport::data_stream_handler::HeaderInfo;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::sync::{Mutex, Notify, RwLock, oneshot};
use tracing::{debug, error, info, warn};

pub type ActiveSubgroupHeaderMap = Arc<RwLock<HashMap<StreamId, HeaderInfo>>>;

/// Lifecycle status of a track on the relay.
#[derive(Debug, Clone)]
pub enum TrackStatus {
  /// Track created, subscribe forwarded to publisher, awaiting response.
  Pending,
  /// Publisher confirmed with SubscribeOk.
  Confirmed {
    subscribe_parameters: Vec<MessageParameter>,
  },
  /// Publisher rejected with RequestError.
  Rejected {
    error_code: RequestErrorCode,
    reason_phrase: ReasonPhrase,
  },
}

#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum TrackEvent {
  SubgroupObject {
    stream_id: StreamId,
    object: Object,
    header_info: Option<HeaderInfo>,
  },
  Datagram {
    object: Datagram,
  },
  StreamClosed {
    stream_id: StreamId,
  },
  PublisherDisconnected {
    status_code: PublishDoneStatusCode,
    reason: String,
  },
}

#[derive(Debug, Clone)]
pub struct Track {
  /// Stable relay-assigned track identifier, independent of publisher aliases.
  pub relay_track_id: u64,
  pub full_track_name: FullTrackName,
  pub subscription_manager: SubscriptionManager,
  /// Maps publisher_connection_id -> publisher_track_alias for all active publishers.
  pub publisher_aliases: Arc<RwLock<BTreeMap<usize, u64>>>,
  pub(crate) cache: TrackCache,
  pub largest_location: Arc<RwLock<Location>>,
  /// Set once at least one Object (subgroup or datagram) has been seen for this
  /// track, so `largest_location` becomes meaningful (it starts at {0,0}).
  has_objects: Arc<AtomicBool>,
  pub object_logger: ObjectLogger,
  config: &'static AppConfig,
  pub status: Arc<RwLock<TrackStatus>>,
  pub status_notify: Arc<Notify>,
  /// Subscribers waiting for track confirmation: (request_id, connection_id).
  pub pending_subscribers: Arc<RwLock<Vec<(u64, usize)>>>,
  /// Cached track properties from PUBLISH or SUBSCRIBE_OK (relays MUST cache).
  pub track_properties: Arc<RwLock<Vec<TrackProperty>>>,
  /// Original subgroup headers for open publisher streams, keyed by stream_id.
  /// Used so new mid-group subscribers can open a QUIC send stream
  /// Inserted when the first object of a subgroup arrives; removed when the
  /// publisher's unistream closes (stream_closed signal).
  pub active_subgroup_headers: ActiveSubgroupHeaderMap,
  /// Signals the relay's outbound SUBSCRIBE task to reset its stream when the
  /// last downstream subscriber goes away.
  ///
  /// This is only set on the pull path: when a subscriber is the first to create
  /// a track, the relay opens its OWN SUBSCRIBE stream to the publisher and
  /// stores the signal here. It guards that relay-owned stream only — never a
  /// publisher-initiated PUBLISH stream. A track created by a PUBLISH leaves this
  /// None, so a subscriber leaving never cancels the publisher; the pushed track
  /// stays alive as long as the publisher keeps publishing.
  pub upstream_cancel: Arc<Mutex<Option<oneshot::Sender<()>>>>,
  /// Written while a subgroup object is forwarded, cached and counted as largest; read while a subscriber is added and
  /// the largest object read for its cache replay: each object is then either replayed or forwarded live, once. Read,
  /// not exclusive, for subscribers: they need to exclude ingest only, and all viewers of a track SUBSCRIBE at once.
  ingest_lock: Arc<RwLock<()>>,
}

// TODO: this track implementation should be static? At least
// its lifetime should be same as the server's lifetime
impl Track {
  pub fn new(
    relay_track_id: u64,
    full_track_name: FullTrackName,
    config: &'static AppConfig,
    initial_status: TrackStatus,
  ) -> Self {
    crate::server::cache_stats::track(relay_track_id, full_track_name.to_string());
    Track {
      relay_track_id,
      full_track_name: full_track_name.clone(),
      subscription_manager: SubscriptionManager::new(
        relay_track_id,
        full_track_name,
        config.log_folder.clone(),
        config,
      ),
      publisher_aliases: Arc::new(RwLock::new(BTreeMap::new())),
      cache: TrackCache::new(relay_track_id, config.cache_size.into(), config),
      largest_location: Arc::new(RwLock::new(Location::new(0, 0))),
      has_objects: Arc::new(AtomicBool::new(false)),
      object_logger: ObjectLogger::new(config.log_folder.clone()),
      config,
      status: Arc::new(RwLock::new(initial_status)),
      status_notify: Arc::new(Notify::new()),
      pending_subscribers: Arc::new(RwLock::new(Vec::new())),
      track_properties: Arc::new(RwLock::new(Vec::new())),
      active_subgroup_headers: Arc::new(RwLock::new(HashMap::new())),
      upstream_cancel: Arc::new(Mutex::new(None)),
      ingest_lock: Arc::new(RwLock::new(())),
    }
  }

  /// Add a publisher (connection_id -> track_alias) to this track.
  pub async fn add_publisher(&self, connection_id: usize, track_alias: u64) {
    let mut aliases = self.publisher_aliases.write().await;
    aliases.insert(connection_id, track_alias);
    info!(
      "Added publisher {}@alias={} to relay_track_id={}",
      connection_id, track_alias, self.relay_track_id
    );
  }

  /// Remove a publisher by connection_id. Returns the removed alias if found.
  /// If no publishers remain after removal, sends PublisherDisconnected to all subscribers.
  pub async fn remove_publisher(&self, connection_id: usize) -> Option<u64> {
    let removed_alias = {
      let mut aliases = self.publisher_aliases.write().await;
      aliases.remove(&connection_id)
    };

    if let Some(alias) = removed_alias {
      let has_publishers = !self.publisher_aliases.read().await.is_empty();
      info!(
        "Removed publisher {}@alias={} from relay_track_id={} | publishers_remaining={}",
        connection_id, alias, self.relay_track_id, has_publishers
      );

      if !has_publishers && let Err(e) = self.notify_publisher_disconnected().await {
        error!(
          "Failed to notify subscribers after last publisher removed for relay_track_id={}: {:?}",
          self.relay_track_id, e
        );
      }
    }

    removed_alias
  }

  /// Returns true if there is at least one active publisher for this track.
  pub async fn has_publishers(&self) -> bool {
    !self.publisher_aliases.read().await.is_empty()
  }

  /// Whether the given connection is one of this track's publishers.
  pub async fn is_published_by(&self, connection_id: usize) -> bool {
    self
      .publisher_aliases
      .read()
      .await
      .contains_key(&connection_id)
  }

  /// The Largest Object seen for this track, or None if no Objects have been
  /// published yet (so `largest_location`'s default {0,0} is not mistaken for
  /// a real Object).
  pub async fn largest_object(&self) -> Option<Location> {
    if self.has_objects.load(Ordering::Relaxed) {
      Some(self.largest_location.read().await.clone())
    } else {
      None
    }
  }

  /// Transition from Pending to Confirmed. Adds publisher alias and notifies waiters.
  pub async fn confirm(
    &mut self,
    publisher_connection_id: usize,
    publisher_track_alias: u64,
    subscribe_parameters: Vec<MessageParameter>,
    properties: Vec<TrackProperty>,
  ) {
    {
      let mut aliases = self.publisher_aliases.write().await;
      aliases.insert(publisher_connection_id, publisher_track_alias);
    }
    let mut status = self.status.write().await;
    *status = TrackStatus::Confirmed {
      subscribe_parameters,
    };
    drop(status);
    *self.track_properties.write().await = properties;
    self.status_notify.notify_waiters();

    info!(
      "Track confirmed: relay_track_id={} publisher_connection_id={} publisher_alias={}",
      self.relay_track_id, publisher_connection_id, publisher_track_alias
    );
  }

  /// Updates the cached track properties (per spec: most recent set replaces any previous).
  pub async fn set_track_properties(&self, properties: Vec<TrackProperty>) {
    *self.track_properties.write().await = properties;
  }

  /// Transition from Pending to Rejected. Notifies waiters.
  pub async fn reject(&self, error_code: RequestErrorCode, reason_phrase: ReasonPhrase) {
    let mut status = self.status.write().await;
    *status = TrackStatus::Rejected {
      error_code,
      reason_phrase,
    };
    drop(status);
    self.status_notify.notify_waiters();
  }

  pub async fn get_status(&self) -> TrackStatus {
    self.status.read().await.clone()
  }

  pub async fn add_subscription(
    &self,
    subscriber: Arc<MOQTClient>,
    origin_message: impl Into<SubscriptionOrigin>,
    is_switch: bool,
  ) -> Result<Arc<RwLock<Subscription>>, AddRefused> {
    let origin_enum = origin_message.into();
    // A switch keeps the subscription it switches from; any other SUBSCRIBE of a track the connection already
    // has replaces the old request's subscription (the viewer gave it up and asked again)
    if is_switch
      && let Some(sub_guard) = self
        .subscription_manager
        .get_subscription(subscriber.connection_id)
    {
      info!(
        "Subscriber with connection_id: {} already exists in relay_track_id={} (switch subscription)",
        subscriber.connection_id, self.relay_track_id
      );
      // inform the existing subscription about the switch
      let sub = sub_guard.read().await;
      sub.notify_switch().await;
      return Err(AddRefused::SwitchKept);
    }

    let (subscription, replaced) = {
      let _ingest = self.ingest_lock.read().await;
      self
        .subscription_manager
        .add_subscription(
          subscriber,
          origin_enum,
          self.cache.clone(),
          Arc::clone(&self.active_subgroup_headers),
          self.largest_object().await,
        )?
    };
    // the old one's last write may be in flight: its reset waits for it, the joiner must not
    if let Some(old) = replaced {
      tokio::spawn(old.cancel());
    }

    if is_switch {
      subscription.read().await.notify_switch().await;
    }

    Ok(subscription)
  }

  // return the subscription for the client
  // subscriber_id is the connection id of the client
  pub async fn get_subscription(&self, subscriber_id: usize) -> Option<Arc<RwLock<Subscription>>> {
    self
      .subscription_manager
      .get_subscription(subscriber_id)
  }

  /// See `SubscriptionManager::remove_subscription`. A track its publisher pushes (PUBLISH: it has publishers, and
  /// the relay holds no upstream subscription of its own) is not closed by its last subscriber leaving.
  pub async fn remove_subscription(&self, subscriber_id: usize, request_id: Option<u64>) -> (Option<RetiredSubscription>, bool) {
    let pushed = self.upstream_cancel.lock().await.is_none() && self.has_publishers().await;
    self.subscription_manager.remove_subscription(subscriber_id, request_id, !pushed)
  }

  pub async fn get_subscription_of(&self, subscriber_id: usize, request_id: u64) -> Option<Arc<RwLock<Subscription>>> {
    self.subscription_manager.get_subscription_of(subscriber_id, request_id)
  }

  pub async fn is_closed(&self) -> bool {
    self.subscription_manager.is_closed()
  }

  pub async fn subscriber_count(&self) -> usize {
    self.subscription_manager.subscriber_count()
  }

  pub async fn new_subgroup_object(
    &self,
    stream_id: &StreamId,
    object: &Object,
    header_info: Option<&HeaderInfo>,
  ) -> Result<(), anyhow::Error> {
    let asked = std::time::Instant::now();
    let _ingest = self.ingest_lock.write().await;
    moqtail::log::note_lock_wait(asked.elapsed());
    crate::server::cache_stats::upstream(self.relay_track_id, object.payload.as_ref().map_or(0, |b| b.len()));
    info!(
      "[DATA-SOURCE] relay_track_id={} LIVE object arriving: location={:?} — will broadcast to all current subscribers",
      self.relay_track_id, object.location
    );
    debug!(
      "new_subgroup_object: relay_track_id={} location: {:?} stream_id={} diff_ms={}",
      self.relay_track_id,
      object.location,
      stream_id,
      utils::passed_time_since_start()
    );

    if let Some(h) = header_info {
      info!(
        "new group: relay_track_id={} location: {:?} stream_id={} time={}",
        self.relay_track_id,
        object.location,
        stream_id,
        utils::passed_time_since_start()
      );
      self
        .active_subgroup_headers
        .write()
        .await
        .insert(stream_id.clone(), h.clone());
    }

    // Send single Object event with optional header info
    let event = TrackEvent::SubgroupObject {
      stream_id: stream_id.clone(),
      object: object.clone(),
      header_info: header_info.cloned(),
    };

    self
      .subscription_manager
      .send_event_to_subscribers(event)?;

    if let Ok(fetch_object) = object.clone().try_into_fetch() {
      let (group, subgroup, id) = (fetch_object.group_id, fetch_object.subgroup_id, fetch_object.object_id);
      self.cache.add_object(fetch_object).await;
      // after the object is in: putting it in may first drop an expired copy of the group, and its record with it
      if let Some(HeaderInfo::Subgroup { header }) = header_info
        && header.header_type.is_first_object()
      {
        self.cache.note_first_object(group, subgroup, id);
      }
    } else {
      warn!(
        "new_subgroup_object: object cannot be cached | relay_track_id: {} track_alias: {} location: {:?} stream_id: {} diff_ms: {} object: {:?}",
        self.relay_track_id,
        object.track_alias,
        object.location,
        stream_id,
        utils::passed_time_since_start(),
        object
      );
    }

    // Track-level logging - log every object arrival if enabled
    if self.config.enable_object_logging {
      let object_received_time = utils::passed_time_since_start();
      self
        .object_logger
        .log_track_object(self.relay_track_id, object, object_received_time)
        .await;
    }

    // update the largest location
    {
      let mut largest_location = self.largest_location.write().await;
      if object.location.group > largest_location.group
        || (object.location.group == largest_location.group
          && object.location.object > largest_location.object)
      {
        largest_location.group = object.location.group;
        largest_location.object = object.location.object;
      }
    }
    self.has_objects.store(true, Ordering::Relaxed);
    Ok(())
  }

  pub async fn new_datagram(&self, datagram: &Datagram) -> Result<(), anyhow::Error> {
    debug!(
      "new_datagram: relay_track_id={} group: {:?} object_id={} diff_ms={}",
      self.relay_track_id,
      datagram.group_id,
      datagram.object_id,
      utils::passed_time_since_start()
    );

    match Object::try_from_datagram(datagram.clone(), 0) {
      Ok((object, end_of_group)) => {
        if end_of_group {
          debug!(
            "new_datagram: end_of_group received for track: {:?} group: {:?} object_id: {}",
            datagram.track_alias, datagram.group_id, datagram.object_id
          );
        }

        if let Ok(fetch_object) = object.clone().try_into_fetch() {
          self.cache.add_object(fetch_object).await;
        } else {
          warn!(
            "new_datagram: object cannot be cached | relay_track_id={} group: {:?} object_id={} diff_ms={} object: {:?}",
            self.relay_track_id,
            datagram.group_id,
            datagram.object_id,
            utils::passed_time_since_start(),
            object
          );
        }

        // Track-level logging - log every object arrival if enabled
        if self.config.enable_object_logging {
          let object_received_time = utils::passed_time_since_start();
          self
            .object_logger
            .log_track_object(self.relay_track_id, &object, object_received_time)
            .await;
        }
      }
      Err(e) => {
        error!(
          "Failed to convert datagram to object for logging: group: {:?} object_id={} error={}",
          datagram.group_id, datagram.object_id, e
        );
      }
    }

    // update the largest location
    {
      let mut largest_location = self.largest_location.write().await;
      if datagram.group_id > largest_location.group
        || (datagram.group_id == largest_location.group
          && datagram.object_id > largest_location.object)
      {
        largest_location.group = datagram.group_id;
        largest_location.object = datagram.object_id;
      }
    }
    self.has_objects.store(true, Ordering::Relaxed);

    let event = TrackEvent::Datagram {
      object: datagram.clone(),
    };

    self
      .subscription_manager
      .send_event_to_subscribers(event)?;

    Ok(())
  }

  pub async fn stream_closed(&self, stream_id: &StreamId) -> Result<(), anyhow::Error> {
    self.active_subgroup_headers.write().await.remove(stream_id);

    let event = TrackEvent::StreamClosed {
      stream_id: stream_id.clone(),
    };

    self
      .subscription_manager
      .send_event_to_subscribers(event)?;

    Ok(())
  }

  /// Send PublisherDisconnected event to all subscribers.
  /// Called internally by remove_publisher() when the last publisher leaves.
  pub async fn notify_publisher_disconnected(&self) -> Result<(), anyhow::Error> {
    info!(
      "All publishers gone for relay_track_id={} - notifying all subscribers",
      self.relay_track_id
    );

    self
      .notify_publish_done(
        PublishDoneStatusCode::TrackEnded,
        "Publisher disconnected".to_string(),
      )
      .await
  }

  /// Fan a PUBLISH_DONE out to all subscribers with the given status/reason.
  /// Used when an upstream publisher signals it is done for the track, so the
  /// upstream's status code is relayed downstream verbatim rather than being
  /// flattened to a generic disconnect.
  pub async fn notify_publish_done(
    &self,
    status_code: PublishDoneStatusCode,
    reason: String,
  ) -> Result<(), anyhow::Error> {
    let event = TrackEvent::PublisherDisconnected {
      status_code,
      reason,
    };

    self
      .subscription_manager
      .send_event_to_subscribers(event)?;

    Ok(())
  }
}

// TODO: Test

#[cfg(test)]
mod tests {
  use super::*;
  use crate::server::config::tests::test_config;
  use moqtail::model::common::tuple::{Tuple, TupleField};
  use moqtail::model::control::{setup::Setup, subscribe::Subscribe};
  use moqtail::transport::connection::TransportConnection;
  use wtransport::{ClientConfig, Endpoint, Identity, ServerConfig};

  /// A viewer's client on a real loopback connection (a `Subscription` needs one). The endpoints and the dialing
  /// side are returned to keep the connection open for the test body.
  async fn loopback_client(connection_id: usize) -> (Arc<MOQTClient>, wtransport::Connection, impl Sized) {
    loopback_client_limited(connection_id, None).await
  }

  /// `uni_streams`: how many one-way streams the viewer lets the relay hold open at once (HTTP/3's own included), None = the default
  async fn loopback_client_limited(connection_id: usize, uni_streams: Option<u32>) -> (Arc<MOQTClient>, wtransport::Connection, impl Sized) {
    let identity = Identity::self_signed(["localhost"]).unwrap();
    let hash = identity.certificate_chain().as_slice()[0].hash();
    let server = Endpoint::server(ServerConfig::builder().with_bind_default(0).with_identity(identity).build()).unwrap();
    let port = server.local_addr().unwrap().port();
    let mut config = ClientConfig::builder().with_bind_default().with_server_certificate_hashes([hash]).build();
    if let Some(n) = uni_streams {
      let mut transport = wtransport::config::QuicTransportConfig::default();
      transport.max_concurrent_uni_streams(n.into());
      config.quic_config_mut().transport_config(Arc::new(transport));
    }
    let dialer = Endpoint::client(config).unwrap();
    let (accepted, dialed) = tokio::join!(
      async { server.accept().await.await.unwrap().accept().await.unwrap() },
      async { dialer.connect(format!("https://localhost:{port}")).await.unwrap() },
    );
    let connection = Arc::new(TransportConnection::WebTransport(accepted));
    let client = MOQTClient::with_send_log(connection_id, connection, Arc::new(Setup::new(vec![])), Default::default(), None);
    (Arc::new(client), dialed, (server, dialer))
  }

  /// A browser lets the relay hold about 100 one-way streams open at once and Campus has 565 tiles: the open of the stream past the
  /// limit waits for room. It held the viewer's stream table locked meanwhile, so no stream the viewer already had was written again.
  #[tokio::test]
  async fn a_stream_waiting_for_the_viewers_stream_limit_holds_no_lock() {
    use crate::server::stream_id::StreamId;
    use std::time::Duration;
    let (client, _dialed, _connection_open) = loopback_client_limited(1, Some(6)).await;
    let ids: Vec<StreamId> = (0..12).map(|track| StreamId::new_subgroup(track, 0, Some(0)).scoped_to(track)).collect();
    let opens: Vec<_> = ids
      .iter()
      .cloned()
      .map(|id| {
        let client = client.clone();
        tokio::spawn(async move { client.open_stream(&id, bytes::Bytes::from_static(b"header"), 0, None).await.is_ok() })
      })
      .collect();
    tokio::time::sleep(Duration::from_millis(500)).await;
    let waiting = opens.iter().filter(|open| !open.is_finished()).count();
    assert!(waiting > 0 && waiting < ids.len(), "{waiting} of {} opens wait: the limit must stop some and not all", ids.len());
    for id in &ids {
      let looked_up = tokio::time::timeout(Duration::from_secs(1), client.get_stream(id)).await;
      assert!(looked_up.is_ok(), "the stream table is locked by an open that waits for the viewer's stream limit");
    }
  }

  fn subscribe(request_id: u64) -> Subscribe {
    Subscribe::new(request_id, Tuple::from_utf8_path("ns"), TupleField::from_utf8("tile"), vec![])
  }

  /// The viewer's buffer evicted the track (request 1) and asked for it again (request 2); the cancel of request 1
  /// reaches the relay after the new SUBSCRIBE. It must leave request 2's subscription in place.
  #[tokio::test]
  async fn stale_cancel_keeps_the_new_subscription() {
    let config: &'static _ = Box::leak(Box::new(test_config(10)));
    let track = Track::new(1, FullTrackName::try_new("ns", "tile").unwrap(), config, TrackStatus::Pending);
    let (client, _dialed, _connection_open) = loopback_client(1).await;

    track.add_subscription(client.clone(), subscribe(1), false).await.unwrap();
    let _ = track.add_subscription(client.clone(), subscribe(2), false).await;
    track.remove_subscription(client.connection_id, Some(1)).await;

    assert_eq!(track.subscriber_count().await, 1, "after the cancel of the old request 1 the viewer has no subscription left (request 2 lost)");
  }

  /// What `join_track` stores in the viewer's map after `add_subscription`, when the track changed in between: an
  /// UNSUBSCRIBE of the request (the map must not keep the retired subscription) or a newer SUBSCRIBE (the map must
  /// hold the newer one). Tests `store_in_client_map` on those orders, not the race inside `join_track`.
  #[tokio::test]
  async fn the_client_map_follows_the_track_after_a_late_insert() {
    use crate::server::message_handlers::subscribe_handler::store_in_client_map;
    let config: &'static _ = Box::leak(Box::new(test_config(10)));
    let name = FullTrackName::try_new("ns", "tile").unwrap();
    let track = Track::new(1, name.clone(), config, TrackStatus::Pending);
    let (client, _dialed, _connection_open) = loopback_client(1).await;
    let (other, _dialed2, _connection_open2) = loopback_client(2).await;
    track.add_subscription(other, subscribe(9), false).await.unwrap(); // keeps the track open
    let entry = || client.subscriptions.get_subscription(&name);

    let cancelled = track.add_subscription(client.clone(), subscribe(1), false).await.unwrap();
    track.remove_subscription(client.connection_id, Some(1)).await;
    store_in_client_map(&track, &client, &name, &cancelled).await;
    assert!(entry().is_none(), "the viewer's map kept the subscription request 1's cancel retired");

    let replaced = track.add_subscription(client.clone(), subscribe(2), false).await.unwrap();
    let newer = track.add_subscription(client.clone(), subscribe(3), false).await.unwrap();
    store_in_client_map(&track, &client, &name, &newer).await;
    store_in_client_map(&track, &client, &name, &replaced).await;
    assert!(entry().is_some_and(|w| w.ptr_eq(&Arc::downgrade(&newer))), "request 2's late insert replaced request 3's entry");
  }

  /// The object ids of every data stream `dialed` receives, with its track alias, in arrival order. A stream ends when
  /// it is finished or reset, or after 1 s without an object (the relay keeps a group's stream open).
  fn read_streams(dialed: wtransport::Connection) -> Arc<std::sync::Mutex<Vec<(u64, Vec<u64>)>>> {
    use moqtail::transport::{connection::TransportRecvStream, data_stream_handler::RecvDataStream};
    let streams: Arc<std::sync::Mutex<Vec<(u64, Vec<u64>)>>> = Default::default();
    let out = streams.clone();
    tokio::spawn(async move {
      while let Ok(recv) = dialed.accept_uni().await {
        let streams = streams.clone();
        tokio::spawn(async move {
          let stream = RecvDataStream::new(TransportRecvStream::WebTransport(recv), Default::default());
          let (mut alias, mut ids) = (None, Vec::new());
          while let Ok((_, Some(object))) = tokio::time::timeout(std::time::Duration::from_secs(1), stream.next_object()).await {
            alias = Some(object.track_alias);
            ids.push(object.location.object);
          }
          if let Some(alias) = alias {
            streams.lock().unwrap().push((alias, ids));
          }
        });
      }
    });
    out
  }

  /// A track its publisher PUBLISHed (draft-18 §9.5, way 1) has no subscriber while its objects arrive: the relay
  /// caches them all the same (§9.1), and a viewer that SUBSCRIBEs afterwards gets every object once, in order.
  #[tokio::test]
  async fn a_pushed_track_is_cached_without_a_subscriber() {
    use bytes::Bytes;
    use moqtail::model::control::constant::FilterType;
    use moqtail::model::data::{subgroup_header::SubgroupHeader, subgroup_object::SubgroupObject};
    const OBJECTS: u64 = 40;
    let config: &'static _ = Box::leak(Box::new(test_config(10)));
    let track = Track::new(7, FullTrackName::try_new("ns", "tile").unwrap(), config, TrackStatus::Confirmed { subscribe_parameters: vec![] });
    let header = HeaderInfo::Subgroup { header: SubgroupHeader::new_with_explicit_id(7, 0, 1, Some(1), true, true, true) };
    let stream_id = StreamId::new_subgroup(7, 0, Some(1));
    assert_eq!(track.largest_object().await, None, "a track without objects reports no largest object");
    for object_id in 0..OBJECTS {
      let object = SubgroupObject { object_id, properties: Some(vec![]), object_status: None, payload: Some(Bytes::from_static(b"x")) };
      let object = Object::try_from_subgroup(object, 7, 0, Some(1), Some(1)).unwrap();
      track.new_subgroup_object(&stream_id, &object, (object_id == 0).then_some(&header)).await.unwrap();
    }
    assert_eq!((track.subscriber_count().await, track.largest_object().await), (0, Some(Location::new(0, OBJECTS - 1))));

    let (client, dialed, _connection_open) = loopback_client(1).await;
    let streams = read_streams(dialed);
    let from_start = vec![MessageParameter::SubscriptionFilter { filter_type: FilterType::AbsoluteStart, start_location: Some(Location::new(0, 0)), end_group: None }];
    track.add_subscription(client, Subscribe::new(1, Tuple::from_utf8_path("ns"), TupleField::from_utf8("tile"), from_start), false).await.unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(1500)).await; // the stream read to its end
    assert_eq!(*streams.lock().unwrap(), vec![(7, (0..OBJECTS).collect::<Vec<u64>>())], "(track alias, object ids) per stream");
  }

  /// A relay forwarding a subgroup that begins with the first object ever published in it sets FIRST_OBJECT
  /// (draft-18 §2.2): a replay from the track's start does, a replay from further in (a tile's tail asked again) does not.
  #[tokio::test]
  async fn a_replay_sets_first_object_only_from_the_subgroups_first_object() {
    use bytes::Bytes;
    use moqtail::model::control::constant::FilterType;
    use moqtail::model::data::{subgroup_header::SubgroupHeader, subgroup_object::SubgroupObject};
    use moqtail::transport::{connection::TransportRecvStream, data_stream_handler::RecvDataStream};
    let config: &'static _ = Box::leak(Box::new(test_config(10)));
    let track = Track::new(7, FullTrackName::try_new("ns", "tile").unwrap(), config, TrackStatus::Confirmed { subscribe_parameters: vec![] });
    let header = HeaderInfo::Subgroup { header: SubgroupHeader::new_with_explicit_id(7, 0, 1, Some(1), true, true, true) };
    for object_id in 0..10 {
      let object = SubgroupObject { object_id, properties: Some(vec![]), object_status: None, payload: Some(Bytes::from_static(b"x")) };
      let object = Object::try_from_subgroup(object, 7, 0, Some(1), Some(1)).unwrap();
      track.new_subgroup_object(&StreamId::new_subgroup(7, 0, Some(1)), &object, (object_id == 0).then_some(&header)).await.unwrap();
    }
    for (viewer, start, first_object) in [(1, 0, true), (2, 5, false)] {
      let (client, dialed, _connection_open) = loopback_client(viewer).await;
      let from = vec![MessageParameter::SubscriptionFilter { filter_type: FilterType::AbsoluteStart, start_location: Some(Location::new(0, start)), end_group: None }];
      track.add_subscription(client, Subscribe::new(1, Tuple::from_utf8_path("ns"), TupleField::from_utf8("tile"), from), false).await.unwrap();
      let stream = RecvDataStream::new(TransportRecvStream::WebTransport(dialed.accept_uni().await.unwrap()), Default::default());
      let object = tokio::time::timeout(std::time::Duration::from_secs(5), stream.next_object()).await.unwrap().1.unwrap();
      let Some(HeaderInfo::Subgroup { header }) = stream.get_header_info().await else { panic!("no subgroup header") };
      assert_eq!((object.location.object, header.header_type.is_first_object()), (start, first_object), "replay from object {start}");
    }
  }

  /// K viewers SUBSCRIBE one track from the start at once while its objects arrive, and one more viewer sends two
  /// SUBSCRIBEs of it together (requests 1 and 2; the later replaces the earlier). Each viewer must get every object
  /// once and in order on one stream, replayed from the cache or forwarded live (`ingest_lock`), and the track must end
  /// with one subscription and one event sender per viewer (both inserted under the table lock).
  #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
  async fn late_joiners_get_every_object_once_in_order() {
    use bytes::Bytes;
    use moqtail::model::control::constant::FilterType;
    use moqtail::model::data::{subgroup_header::SubgroupHeader, subgroup_object::SubgroupObject};
    const ROUNDS: u64 = 8;
    const TRACKS: u64 = 6;
    const OBJECTS: u64 = 40;
    const K: usize = 8;
    let config: &'static _ = Box::leak(Box::new(test_config(10)));
    let from_start = vec![MessageParameter::SubscriptionFilter {
      filter_type: FilterType::AbsoluteStart,
      start_location: Some(Location::new(0, 0)),
      end_group: None,
    }];
    let subscribe = |request_id| Subscribe::new(request_id, Tuple::from_utf8_path("ns"), TupleField::from_utf8("tile"), from_start.clone());
    for round in 0..ROUNDS {
      let mut viewers = Vec::new();
      for c in 0..=K {
        let (client, dialed, open) = loopback_client(c + 1).await;
        viewers.push((client, read_streams(dialed), open));
      }
      let mut races = Vec::new();
      for t in 0..TRACKS {
        let id = 1000 + round * TRACKS + t;
        let track = Arc::new(Track::new(id, FullTrackName::try_new("ns", &format!("tile{id}")).unwrap(), config, TrackStatus::Pending));
        races.push(tokio::spawn({
          let track = track.clone();
          async move {
            let header = HeaderInfo::Subgroup { header: SubgroupHeader::new_with_explicit_id(id, 0, 0, Some(128), true, false, true) };
            let stream_id = StreamId::new_subgroup(id, 0, Some(0));
            for object_id in 0..OBJECTS {
              let object = SubgroupObject { object_id, properties: Some(vec![]), object_status: None, payload: Some(Bytes::from_static(b"x")) };
              let object = Object::try_from_subgroup(object, id, 0, Some(0), Some(128)).unwrap();
              track.new_subgroup_object(&stream_id, &object, (object_id == 0).then_some(&header)).await.unwrap();
              tokio::task::yield_now().await;
            }
          }
        }));
        for (c, (client, _, _)) in viewers.iter().enumerate() {
          let requests: &[u64] = if c == K { &[1, 2] } else { &[1] };
          for &request_id in requests {
            let (track, client, subscribe) = (track.clone(), client.clone(), subscribe(request_id));
            let yields = (id as usize + c * 5 + request_id as usize) % 13;
            races.push(tokio::spawn(async move {
              for _ in 0..yields {
                tokio::task::yield_now().await;
              }
              track.add_subscription(client, subscribe, false).await.unwrap();
            }));
          }
        }
        races.push(tokio::spawn(async move {
          tokio::time::sleep(std::time::Duration::from_millis(500)).await;
          assert_eq!((track.subscriber_count().await, track.subscription_manager.sender_count()), (K + 1, K + 1), "track {id}: (subscriptions, event senders), one each per viewer");
        }));
      }
      for race in races {
        race.await.unwrap();
      }
      tokio::time::sleep(std::time::Duration::from_millis(1500)).await; // every stream read to its end
      let want: Vec<u64> = (0..OBJECTS).collect();
      for (c, (_, streams, _)) in viewers.iter().enumerate() {
        let streams = streams.lock().unwrap();
        let mut by_track: HashMap<u64, Vec<&Vec<u64>>> = HashMap::new();
        for (alias, ids) in streams.iter() {
          by_track.entry(*alias).or_default().push(ids);
        }
        assert_eq!(by_track.len() as u64, TRACKS, "round {round} viewer {c}: tracks received");
        for (alias, got) in by_track {
          let complete = got.iter().filter(|ids| ***ids == want).count();
          // the viewer with two requests: the replaced request's stream is reset, so it may also hold part of the track
          let partial_ok = c == K && got.iter().all(|ids| ids.windows(2).all(|w| w[0] < w[1]));
          assert!(
            complete == 1 && (got.len() == 1 || partial_ok),
            "round {round} viewer {c} track alias {alias}: object ids per stream {got:?}, want 0..{OBJECTS} once and in order"
          );
        }
      }
    }
  }
}
