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
  /// Held while a subgroup object is forwarded, cached and counted as largest, and while a subscriber is added and
  /// the largest object read for its cache replay: each object is then either replayed or forwarded live, once.
  ingest_lock: Arc<Mutex<()>>,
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
      ingest_lock: Arc::new(Mutex::new(())),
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
        .await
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
      let _ingest = self.ingest_lock.lock().await;
      self
        .subscription_manager
        .add_subscription(
          subscriber,
          origin_enum,
          self.cache.clone(),
          Arc::clone(&self.active_subgroup_headers),
          self.largest_object().await,
        )
        .await?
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
      .await
  }

  /// See `SubscriptionManager::remove_subscription`. A track its publisher pushes (PUBLISH: it has publishers, and
  /// the relay holds no upstream subscription of its own) is not closed by its last subscriber leaving.
  pub async fn remove_subscription(&self, subscriber_id: usize, request_id: Option<u64>) -> (Option<RetiredSubscription>, bool) {
    let pushed = self.upstream_cancel.lock().await.is_none() && self.has_publishers().await;
    self.subscription_manager.remove_subscription(subscriber_id, request_id, !pushed).await
  }

  pub async fn get_subscription_of(&self, subscriber_id: usize, request_id: u64) -> Option<Arc<RwLock<Subscription>>> {
    self.subscription_manager.get_subscription_of(subscriber_id, request_id).await
  }

  pub async fn is_closed(&self) -> bool {
    self.subscription_manager.is_closed().await
  }

  pub async fn subscriber_count(&self) -> usize {
    self.subscription_manager.subscriber_count().await
  }

  pub async fn new_subgroup_object(
    &self,
    stream_id: &StreamId,
    object: &Object,
    header_info: Option<&HeaderInfo>,
  ) -> Result<(), anyhow::Error> {
    let _ingest = self.ingest_lock.lock().await;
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
      .send_event_to_subscribers(event)
      .await?;

    if let Ok(fetch_object) = object.clone().try_into_fetch() {
      self.cache.add_object(fetch_object).await;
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
      .send_event_to_subscribers(event)
      .await?;

    Ok(())
  }

  pub async fn stream_closed(&self, stream_id: &StreamId) -> Result<(), anyhow::Error> {
    self.active_subgroup_headers.write().await.remove(stream_id);

    let event = TrackEvent::StreamClosed {
      stream_id: stream_id.clone(),
    };

    self
      .subscription_manager
      .send_event_to_subscribers(event)
      .await?;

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
      .send_event_to_subscribers(event)
      .await?;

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
  async fn loopback_client() -> (Arc<MOQTClient>, impl Sized) {
    let identity = Identity::self_signed(["localhost"]).unwrap();
    let hash = identity.certificate_chain().as_slice()[0].hash();
    let server = Endpoint::server(ServerConfig::builder().with_bind_default(0).with_identity(identity).build()).unwrap();
    let port = server.local_addr().unwrap().port();
    let dialer =
      Endpoint::client(ClientConfig::builder().with_bind_default().with_server_certificate_hashes([hash]).build()).unwrap();
    let (accepted, dialed) = tokio::join!(
      async { server.accept().await.await.unwrap().accept().await.unwrap() },
      async { dialer.connect(format!("https://localhost:{port}")).await.unwrap() },
    );
    let connection = Arc::new(TransportConnection::WebTransport(accepted));
    let client = MOQTClient::with_send_log(1, connection, Arc::new(Setup::new(vec![])), Default::default(), None);
    (Arc::new(client), (server, dialer, dialed))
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
    let (client, _connection_open) = loopback_client().await;

    track.add_subscription(client.clone(), subscribe(1), false).await.unwrap();
    let _ = track.add_subscription(client.clone(), subscribe(2), false).await;
    track.remove_subscription(client.connection_id, Some(1)).await;

    assert_eq!(track.subscriber_count().await, 1, "after the cancel of the old request 1 the viewer has no subscription left (request 2 lost)");
  }
}
