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

use crate::server::{subscription::SubscriptionOrigin, track::ActiveSubgroupHeaderMap};

use super::client::MOQTClient;
use super::config::AppConfig;
use super::subscription::Subscription;
use super::track::TrackEvent;
use super::utils;
use moqtail::model::data::full_track_name::FullTrackName;
use std::{collections::BTreeMap, collections::HashMap, sync::Arc};
use tokio::sync::RwLock;
use tokio::sync::mpsc::UnboundedSender;
use tracing::{debug, error, info, warn};

/// Number of partitions for subscriber senders management to reduce lock contention.
/// Each partition contains a separate HashMap protected by its own RwLock.
/// Higher values reduce contention but increase memory overhead.
/// Should be a power of 2 for optimal modulo performance.
const SUBSCRIBER_PARTITION_COUNT: usize = 16;

pub type SubscriberSenderMap = HashMap<usize, UnboundedSender<TrackEvent>>;
pub type SubscriberSenderLock = Arc<std::sync::RwLock<SubscriberSenderMap>>;
pub type SubscriberSenderList = Vec<SubscriberSenderLock>;

/// Per connection: the request id of its subscription, next to the subscription, so a request can be matched
/// without locking the subscription.
#[derive(Debug)]
struct SubscriptionTable<T> {
  entries: BTreeMap<usize, (u64, T)>,
  /// Set, under the same lock as the entries, by the removal that empties the table when it may close it (`may_close`:
  /// not a track a publisher pushes). The caller of that removal also removes the track (`TrackManager::leave_track`),
  /// so a SUBSCRIBE that still holds the track must not join it: it would be on a track nobody serves.
  closed: bool,
}

#[derive(Debug, PartialEq)]
pub(crate) enum AddRefused {
  /// The last subscription was removed; the caller takes a fresh track.
  Closed,
  /// The connection already has a subscription under this request id (request ids are unique per session, so the
  /// same id again cannot be a retry).
  SameRequest,
  /// A switch keeps the subscription it switches from; nothing is added.
  SwitchKept,
}

impl<T> SubscriptionTable<T> {
  fn new() -> Self {
    Self { entries: BTreeMap::new(), closed: false }
  }

  /// Whether `add` would take this request, checked before a subscription is built for it.
  fn check_add(&self, connection_id: usize, request_id: u64) -> Result<(), AddRefused> {
    if self.closed {
      return Err(AddRefused::Closed);
    }
    if self.entries.get(&connection_id).is_some_and(|(id, _)| *id == request_id) {
      return Err(AddRefused::SameRequest);
    }
    Ok(())
  }

  /// Put `value` under `connection_id`, replacing a different request's entry (returned with its request id). The
  /// caller has checked `check_add` under the same lock.
  fn add(&mut self, connection_id: usize, request_id: u64, value: T) -> Option<(u64, T)> {
    self.entries.insert(connection_id, (request_id, value))
  }

  /// The entry of `connection_id` if it belongs to `request_id`.
  fn get_of(&self, connection_id: usize, request_id: u64) -> Option<&T> {
    self.entries.get(&connection_id).filter(|(id, _)| *id == request_id).map(|(_, v)| v)
  }

  /// Remove the entry of `connection_id`; with `request_id`, only if it belongs to that request. Returns the entry
  /// and whether this removal emptied the table and closed it (`may_close`: a track its publisher pushes is never
  /// closed, it outlives its subscribers).
  fn remove(&mut self, connection_id: usize, request_id: Option<u64>, may_close: bool) -> (Option<T>, bool) {
    let matches = self.entries.get(&connection_id).is_some_and(|(id, _)| request_id.is_none_or(|r| r == *id));
    let entry = if matches { self.entries.remove(&connection_id).map(|(_, v)| v) } else { None };
    let closed = entry.is_some() && self.entries.is_empty() && may_close;
    self.closed |= closed;
    (entry, closed)
  }
}

/// A subscription taken out of the table together with its event sender. The sender must outlive `cancel`: dropped
/// first, the subscription's task would see its channel close and FIN its streams before they are reset.
pub(crate) struct RetiredSubscription {
  subscription: Arc<RwLock<Subscription>>,
  sender: Option<UnboundedSender<TrackEvent>>,
}

impl RetiredSubscription {
  /// Resets the subscription's data streams and finishes it; returns it.
  pub async fn cancel(self) -> Arc<RwLock<Subscription>> {
    self.subscription.read().await.cancel().await;
    drop(self.sender);
    self.subscription
  }
}

/// The table and the sender partitions are std locks, never held across an await: all viewers of a track SUBSCRIBE at
/// once, and on a tokio lock each waits for the runtime to poll the one before it, a wait that grows with the viewers
/// the relay serves (`TrackSubscriptionMap`, same cause). `add_subscription` holds the table's write lock while it
/// builds the subscription (`Subscription::new`: allocations, the connection's `priority_log` push, `tokio::spawn`) and
/// inserts its sender, so a refused request never starts a subscription and ingest never sees a table without its sender.
#[derive(Debug, Clone)]
pub(crate) struct SubscriptionManager {
  relay_track_id: u64,
  full_track_name: FullTrackName,
  subscriptions: Arc<std::sync::RwLock<SubscriptionTable<Arc<RwLock<Subscription>>>>>,
  subscriber_senders: Arc<SubscriberSenderList>,
  log_folder: String,
  config: &'static AppConfig,
}

impl SubscriptionManager {
  pub fn new(
    relay_track_id: u64,
    full_track_name: FullTrackName,
    log_folder: String,
    config: &'static AppConfig,
  ) -> Self {
    // Initialize partitioned subscriber senders
    let mut subscriber_senders = Vec::with_capacity(SUBSCRIBER_PARTITION_COUNT);
    for _ in 0..SUBSCRIBER_PARTITION_COUNT {
      subscriber_senders.push(Arc::new(std::sync::RwLock::new(HashMap::new())));
    }

    SubscriptionManager {
      relay_track_id,
      full_track_name,
      subscriptions: Arc::new(std::sync::RwLock::new(SubscriptionTable::new())),
      subscriber_senders: Arc::from(subscriber_senders),
      log_folder,
      config,
    }
  }

  /// Calculate the partition index for subscriber distribution across buckets.
  /// This method implements a load balancing strategy to distribute subscribers
  /// across multiple buckets to improve performance and reduce contention.
  fn get_subscriber_partition_index(&self, subscriber_id: usize) -> usize {
    // Convert to bytes for fnv_hash function
    let value_bytes = subscriber_id.to_le_bytes();
    (utils::fnv_hash(&value_bytes) % SUBSCRIBER_PARTITION_COUNT as u64) as usize
  }

  /// Get the subscriber sender for a specific subscriber
  fn _get_subscriber_sender(
    &self,
    subscriber_id: usize,
  ) -> Option<UnboundedSender<TrackEvent>> {
    let partition_index = self.get_subscriber_partition_index(subscriber_id);
    let senders = self.subscriber_senders[partition_index].read().unwrap();
    senders.get(&subscriber_id).cloned()
  }

  pub fn get_all_subscriptions(&self) -> Vec<Arc<RwLock<Subscription>>> {
    let subs = self.subscriptions.read().unwrap();
    subs.entries.values().map(|(_, s)| s.clone()).collect()
  }

  /// Adds the subscription of `subscriber`. A subscription of the same connection under another request id (the
  /// viewer gave the track up and asked again) is replaced in one step, so the count never drops to 0 and the
  /// cancel of the old request cannot tear the track down; the caller cancels the returned old one.
  pub fn add_subscription(
    &self,
    subscriber: Arc<MOQTClient>,
    origin_message: SubscriptionOrigin,
    cache: super::track_cache::TrackCache,
    active_subgroup_headers: ActiveSubgroupHeaderMap,
    largest: Option<moqtail::model::common::location::Location>,
  ) -> Result<(Arc<RwLock<Subscription>>, Option<RetiredSubscription>), AddRefused> {
    let connection_id = { subscriber.connection_id };
    let request_id = origin_message.request_id();

    info!(
      "Adding subscription for subscriber_id={} to relay_track_id={} subscription message: {:?}",
      connection_id, self.relay_track_id, origin_message
    );

    // Refusal is decided before the subscription exists: building one starts its task and its cache replay
    let mut subscriptions = self.subscriptions.write().unwrap();
    if let Err(refused) = subscriptions.check_add(connection_id, request_id) {
      if refused == AddRefused::SameRequest {
        error!(
          "Subscriber with connection_id={} already has request_id={} in relay_track_id={}",
          connection_id, request_id, self.relay_track_id
        );
      }
      return Err(refused);
    }

    // Create a separate unbounded channel for this subscriber
    let (event_tx, event_rx) = tokio::sync::mpsc::unbounded_channel::<TrackEvent>();

    let subscription = Subscription::new(
      self.relay_track_id,
      self.full_track_name.clone(),
      origin_message,
      subscriber.clone(),
      event_rx,
      cache,
      connection_id,
      self.log_folder.clone(),
      self.config,
      active_subgroup_headers,
      largest,
    );
    let subscription = Arc::new(RwLock::new(subscription));

    let old = subscriptions.add(connection_id, request_id, subscription.clone());

    // Store the sender for this subscriber in the appropriate partition
    let partition_index = self.get_subscriber_partition_index(connection_id);
    let old_sender = self.subscriber_senders[partition_index].write().unwrap().insert(connection_id, event_tx);
    drop(subscriptions);

    let replaced = old.map(|(old_request_id, old_subscription)| {
      warn!(
        "Replaced the subscription of subscriber_id={} in relay_track_id={}: old_request_id={} new_request_id={}",
        connection_id, self.relay_track_id, old_request_id, request_id
      );
      RetiredSubscription { subscription: old_subscription, sender: old_sender }
    });
    Ok((subscription, replaced))
  }

  /// The subscription of `connection_id` for `request_id`, if it is still the connection's current one.
  pub fn get_subscription_of(&self, connection_id: usize, request_id: u64) -> Option<Arc<RwLock<Subscription>>> {
    self.subscriptions.read().unwrap().get_of(connection_id, request_id).cloned()
  }

  /// Whether the last subscription has left: no subscription can be added any more.
  pub fn is_closed(&self) -> bool {
    self.subscriptions.read().unwrap().closed
  }

  // return the subscription for the client
  // subscriber_id is the connection id of the client
  pub fn get_subscription(&self, subscriber_id: usize) -> Option<Arc<RwLock<Subscription>>> {
    debug!(
      "Getting subscription for subscriber_id={} from relay_track_id={}",
      subscriber_id, self.relay_track_id
    );
    let subscriptions = self.subscriptions.read().unwrap();
    // find the subscription by subscriber_id and finish it
    subscriptions.entries.get(&subscriber_id).map(|(_, s)| s.clone())
  }

  /// Takes the subscription of `subscriber_id` out, for the caller to `cancel`: only the one of `request_id` (a stale
  /// request, already replaced by a newer one of the connection, removes nothing), or with `None` whatever the
  /// connection has. Also returns whether this removal closed the track (it emptied it and `may_close`), in the same
  /// critical section so no add can slip in before the caller removes the track.
  pub fn remove_subscription(
    &self,
    subscriber_id: usize,
    request_id: Option<u64>,
    may_close: bool,
  ) -> (Option<RetiredSubscription>, bool) {
    let mut subscriptions = self.subscriptions.write().unwrap();
    let (entry, closed) = subscriptions.remove(subscriber_id, request_id, may_close);
    let Some(subscription) = entry else {
      return (None, false);
    };
    // The sender goes with the entry, under the same lock, so a newer entry's sender is never touched
    let partition_index = self.get_subscriber_partition_index(subscriber_id);
    let sender = self.subscriber_senders[partition_index].write().unwrap().remove(&subscriber_id);
    drop(subscriptions);
    info!(
      "Removed subscription for subscriber_id={} request_id={:?} from relay_track_id={} (sender disposed: {})",
      subscriber_id, request_id, self.relay_track_id, sender.is_some()
    );
    (Some(RetiredSubscription { subscription, sender }), closed)
  }

  pub fn subscriber_count(&self) -> usize {
    self.subscriptions.read().unwrap().entries.len()
  }

  /// Event senders over all partitions: one per entry of the table.
  #[cfg(test)]
  pub fn sender_count(&self) -> usize {
    self.subscriber_senders.iter().map(|p| p.read().unwrap().len()).sum()
  }

  // Send event to all subscribers
  pub fn send_event_to_subscribers(
    &self,
    event: TrackEvent,
  ) -> Result<Vec<usize>, anyhow::Error> {
    let mut failed_subscribers = Vec::new();
    let mut total_subscribers = 0;

    // Iterate through all partitions
    for partition in self.subscriber_senders.iter() {
      let senders = partition.read().unwrap();

      if !senders.is_empty() {
        total_subscribers += senders.len();

        for (subscriber_id, sender) in senders.iter() {
          if let Err(e) = sender.send(event.clone()) {
            error!(
              "Failed to send event to subscriber {}: {}",
              subscriber_id, e
            );
            failed_subscribers.push(*subscriber_id);
          }
        }
      }
    }

    if !failed_subscribers.is_empty() {
      error!(
        "{:?} event sent to {} subscribers, {} failed for relay_track_id={}",
        event,
        total_subscribers - failed_subscribers.len(),
        failed_subscribers.len(),
        self.relay_track_id
      );
    } else if total_subscribers > 0 {
      debug!(
        "{:?} event sent successfully to {} subscribers for relay_track_id={}",
        event, total_subscribers, self.relay_track_id
      );
    }

    Ok(failed_subscribers)
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn table() -> SubscriptionTable<&'static str> {
    SubscriptionTable::new()
  }

  #[test]
  fn replacement_keeps_one_entry_and_returns_the_old() {
    let mut m = table();
    assert_eq!(m.add(7, 1, "old"), None);
    assert_eq!(m.add(7, 2, "new"), Some((1, "old")));
    assert_eq!(m.entries.len(), 1);
    assert_eq!(m.entries[&7], (2, "new"));
  }

  #[test]
  fn the_same_request_id_is_refused() {
    let mut m = table();
    m.add(7, 1, "a");
    assert_eq!(m.check_add(7, 1), Err(AddRefused::SameRequest));
  }

  #[test]
  fn removal_with_a_stale_request_id_removes_nothing() {
    let mut m = table();
    m.add(7, 1, "old");
    m.add(7, 2, "new");
    assert_eq!(m.remove(7, Some(1), true), (None, false));
    assert_eq!(m.entries[&7], (2, "new"));
    assert!(!m.closed);
  }

  #[test]
  fn removal_with_the_current_request_id_removes_it() {
    let mut m = table();
    m.add(7, 1, "old");
    m.add(7, 2, "new");
    assert_eq!(m.remove(7, Some(2), true), (Some("new"), true));
    assert!(m.entries.is_empty());
    assert_eq!(m.remove(7, Some(2), true), (None, false));
  }

  #[test]
  fn removal_without_a_request_id_removes_the_connection_entry() {
    let mut m = table();
    m.add(7, 3, "a");
    assert_eq!(m.remove(7, None, true), (Some("a"), true));
  }

  #[test]
  fn emptying_a_track_closes_it_and_an_add_is_refused() {
    let mut m = table();
    m.add(7, 1, "a");
    m.add(8, 2, "b");
    assert_eq!(m.remove(7, Some(1), true), (Some("a"), false));
    assert!(!m.closed);
    assert_eq!(m.remove(8, Some(2), true), (Some("b"), true));
    assert_eq!(m.check_add(9, 3), Err(AddRefused::Closed));
  }

  #[test]
  fn removing_the_connection_entry_also_closes_the_table() {
    let mut m = table();
    m.add(7, 1, "a");
    assert_eq!(m.remove(7, None, true), (Some("a"), true));
    assert_eq!(m.check_add(7, 2), Err(AddRefused::Closed));
  }

  #[test]
  fn a_request_matches_only_its_own_entry() {
    let mut m = table();
    m.add(7, 1, "old");
    m.add(7, 2, "new");
    assert_eq!(m.get_of(7, 1), None);
    assert_eq!(m.get_of(7, 2), Some(&"new"));
    assert_eq!(m.get_of(8, 2), None);
  }

  #[test]
  fn check_add_refuses_the_same_request_and_a_closed_table() {
    let mut m = table();
    m.add(7, 1, "a");
    assert_eq!(m.check_add(7, 1), Err(AddRefused::SameRequest));
    assert_eq!(m.check_add(7, 2), Ok(()));
    m.remove(7, None, true);
    assert_eq!(m.check_add(8, 3), Err(AddRefused::Closed));
  }

  #[test]
  fn a_table_that_may_not_close_stays_open_when_emptied() {
    let mut m = table();
    m.add(7, 1, "a");
    assert_eq!(m.remove(7, Some(1), false), (Some("a"), false));
    assert!(!m.closed);
    assert_eq!(m.check_add(8, 2), Ok(()));
  }
}
