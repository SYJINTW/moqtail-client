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

use crate::server::subscription::Subscription;
use moqtail::model::data::full_track_name::FullTrackName;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::Weak;
use tokio::sync::RwLock;

/// The connection's subscription per track. A std lock held for one map operation, never across an await: a viewer's
/// SUBSCRIBEs all arrive at once, and on a tokio lock each waits for the runtime to poll the one before it, a wait that
/// grows with the sessions the relay serves (`client.rs` `RequestMap`, same cause).
#[derive(Clone, Debug)]
pub struct TrackSubscriptionMap {
  map: Arc<std::sync::RwLock<HashMap<FullTrackName, Weak<RwLock<Subscription>>>>>,
}

impl TrackSubscriptionMap {
  pub fn new() -> Self {
    Self {
      map: Arc::new(std::sync::RwLock::new(HashMap::new())),
    }
  }

  pub fn add_subscription(
    &self,
    track_name: FullTrackName,
    subscription: Weak<RwLock<Subscription>>,
  ) {
    let mut map = self.map.write().unwrap();
    map.insert(track_name, subscription);
  }

  pub fn get_subscription(
    &self,
    track_name: &FullTrackName,
  ) -> Option<Weak<RwLock<Subscription>>> {
    let map = self.map.read().unwrap();
    map.get(track_name).cloned()
  }

  /// Removes the entry only while it is `subscription` (a newer request of the same track overwrites it); true if removed.
  pub fn remove_subscription(&self, track_name: &FullTrackName, subscription: &Weak<RwLock<Subscription>>) -> bool {
    let mut map = self.map.write().unwrap();
    if map.get(track_name).is_some_and(|stored| Weak::ptr_eq(stored, subscription)) {
      map.remove(track_name);
      return true;
    }
    false
  }

  /// Removes the entry of a subscription that no longer exists (its track was removed with it).
  pub fn remove_if_dropped(&self, track_name: &FullTrackName) {
    let mut map = self.map.write().unwrap();
    if map.get(track_name).is_some_and(|stored| stored.strong_count() == 0) {
      map.remove(track_name);
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn add_get_and_remove_subscription() {
    let m = TrackSubscriptionMap::new();

    let tn = FullTrackName::try_new("ns", "track").expect("create track name");

    // initially none
    assert!(m.get_subscription(&tn).is_none());

    // insert a Weak pointer (no real Subscription needed for map semantics)
    let w: Weak<RwLock<Subscription>> = Weak::new();
    m.add_subscription(tn.clone(), w.clone());

    let got = m.get_subscription(&tn);
    assert!(got.is_some());

    // remove should return true
    assert!(m.remove_subscription(&tn, &w));

    // now gone
    assert!(m.get_subscription(&tn).is_none());

    // removing again returns false
    assert!(!m.remove_subscription(&tn, &w));
  }

  #[test]
  fn a_dropped_subscription_entry_is_removed() {
    let m = TrackSubscriptionMap::new();
    let tn = FullTrackName::try_new("ns", "track").expect("create track name");
    m.add_subscription(tn.clone(), Weak::new());
    m.remove_if_dropped(&tn);
    assert!(m.get_subscription(&tn).is_none());
  }
}
