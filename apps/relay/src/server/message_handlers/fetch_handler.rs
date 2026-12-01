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

use crate::server::client::{MOQTClient, UpdateWaits};
use crate::server::subscription::compute_stream_priority;
use crate::server::session_context::{PendingRequest, SessionContext, UpstreamFetchEvent};
use crate::server::stream_id::StreamId;
use crate::server::track::{Track, TrackStatus};
use crate::server::utils::build_stream_id;
use core::result::Result::{Err, Ok};
use moqtail::model::common::location::Location;
use moqtail::model::control::control_message::ControlMessage;
use moqtail::model::control::fetch::Fetch;
use moqtail::model::control::fetch_ok::FetchOk;
use moqtail::model::control::request_error::RequestError;
use moqtail::model::data::fetch_header::FetchHeader;
use moqtail::model::error::RequestErrorCode;
use moqtail::model::error::StreamResetCode;
use moqtail::model::error::TerminationCode;
use moqtail::model::control::request_ok::RequestOk;
use moqtail::model::data::fetch_object::{FetchObject, FetchObjectContext, FetchObjectPayload};
use moqtail::model::parameter::message_parameter::MessageParameter;
use moqtail::model::{common::reason_phrase::ReasonPhrase, control::constant::{FetchType, GroupOrder}};
use moqtail::transport::connection::{TransportKind, TransportSendStream};
use moqtail::transport::control_stream_handler::ControlStreamHandler;
use moqtail::transport::data_stream_handler::{FetchRequest, HeaderInfo};
use bytes::Bytes;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use tokio::sync::{Mutex, mpsc, watch};
use tracing::{error, info, warn};

const UPSTREAM_FETCH_CHANNEL_CAPACITY: usize = 64;

/// Why a standalone FETCH range cannot be served as requested.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FetchRangeError {
  /// No Objects published, or Start Location beyond the Largest Object.
  InvalidRange,
  /// End Location precedes Start Location.
  ProtocolViolation,
}

/// Resolve a standalone FETCH's requested range against the track's Largest
/// Object (`largest` is None when the track has no published Objects). Returns
/// the End Location to advertise in FETCH_OK, clamped to published data when the
/// request overruns it.
///
/// End Location uses the FETCH encoding: the last Object plus 1, or 0 to mean
/// the entire Group.
pub(crate) fn resolve_standalone_fetch_range(
  start: Location,
  requested_end: Location,
  largest: Option<Location>,
) -> Result<Location, FetchRangeError> {
  // 0 in the Object field means "the entire group", i.e. the largest possible
  // end within that group.
  let effective_end = if requested_end.object == 0 {
    Location::new(requested_end.group, u64::MAX)
  } else {
    requested_end.clone()
  };

  // End Location MUST be the same or larger than Start Location.
  if effective_end < start {
    return Err(FetchRangeError::ProtocolViolation);
  }

  // No Objects published, or Start beyond the Largest Object: INVALID_RANGE.
  let Some(largest) = largest else {
    return Err(FetchRangeError::InvalidRange);
  };
  if start > largest {
    return Err(FetchRangeError::InvalidRange);
  }

  // Clamp End Location to {Largest.Group, Largest.Object + 1} when the request
  // extends beyond published data.
  let clamped_end = Location::new(largest.group, largest.object + 1);
  let end_location = if effective_end > clamped_end {
    clamped_end
  } else {
    requested_end
  };
  Ok(end_location)
}

/// Why a fetch's object stream is torn down early: the requester cancelled (or its stream is gone), or the relay's own
/// FETCH upstream failed. Either way the stream is reset: a FIN would still deliver what the stream has buffered, and
/// draft-18 §10.12 has the publisher reset the data stream of a cancelled FETCH.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FetchStop {
  Running,
  Cancelled,
  /// the relay's own FETCH for objects it does not hold failed: refused, cut short or unanswered (draft-18 §10.12.3)
  UpstreamFailed,
}

/// A running FETCH as its requester can still change it: stop it, or give it another subscriber priority (REQUEST_UPDATE,
/// draft-18 §10.2.7). Its one stream gets the QUIC priority a subscription's stream gets: subscriber priority, then
/// publisher priority, then the group (draft-18 §7).
#[derive(Debug)]
pub struct FetchControl {
  stop: watch::Sender<FetchStop>,
  subscriber_priority: AtomicU8,
  /// of the stream's first object; 128 until the stream opens
  publisher_priority: AtomicU8,
  group_order: GroupOrder,
  group: u64,
  stream_id: StreamId,
  /// the track's name, for the send log and the priority log
  track: String,
}

impl FetchControl {
  /// Resets the FETCH's stream, if it is open: QUIC drops what is still queued on it (a FIN would deliver the queue
  /// first). The stream leaves the client's map, so a second call does nothing.
  async fn reset_stream(&self, client: &MOQTClient) {
    if let Some(stream) = client.remove_stream_by_stream_id(&self.stream_id).await {
      // an error: the stream was delivered to its end already
      let _ = stream.lock().await.reset(StreamResetCode::Cancelled.to_u64());
    }
  }

  fn stream_priority(&self) -> i32 {
    compute_stream_priority(self.subscriber_priority.load(Ordering::Relaxed), self.publisher_priority.load(Ordering::Relaxed), self.group_order, self.group)
  }
}

/// A FETCH's stream toward its requester: opened at the first object, each object written without a copy of its payload.
/// It stays in the client's stream map after its last object and FIN, until the request ends (`cancel_fetch`): the relay
/// writes without waiting for the link (`--send-window-mb`), so most of a FETCH is still queued in QUIC when its last
/// object is written, and a new priority or a cancel has to reach that queue.
struct FetchStream {
  client: Arc<MOQTClient>,
  control: Arc<FetchControl>,
  relay_track_id: u64,
  header: Bytes,
  stream: Option<Arc<Mutex<TransportSendStream>>>,
  prev: Option<FetchObjectContext>,
  objects: u64,
}

impl FetchStream {
  /// Opens the stream if it is not open; false when the requester's connection takes none. The requester may have sent
  /// a new priority while there was no stream to set it on: the priority is read again once the stream is in the
  /// client's map, where an update from then on finds it.
  async fn open(&mut self, publisher_priority: u8) -> bool {
    if self.stream.is_some() {
      return true;
    }
    let c = &self.control;
    c.publisher_priority.store(publisher_priority, Ordering::Relaxed);
    let priority = c.stream_priority();
    match self.client.open_stream(&c.stream_id, self.header.clone(), priority, Some(c.track.clone())).await {
      Ok(stream) => {
        if c.stream_priority() != priority {
          self.client.set_stream_priority(&c.stream_id, &c.stream_id.get_stream_id(), c.stream_priority()).await;
        }
        // cancelled while it opened: `cancel_fetch` found no stream to reset
        if *c.stop.borrow() != FetchStop::Running {
          c.reset_stream(&self.client).await;
          return false;
        }
        self.stream = Some(stream);
        true
      }
      Err(e) => {
        error!("handle_fetch_messages | Error opening stream: {:?}", e);
        false
      }
    }
  }

  /// One object to the requester; false when its stream is gone.
  async fn send(&mut self, object: &FetchObjectPayload, from_cache: bool) -> bool {
    if !self.open(object.publisher_priority).await {
      return false;
    }
    let fetch_obj = FetchObject::Object(object.clone());
    let (head, payload) = fetch_obj.serialize_parts(self.prev.as_ref(), self.control.group_order).unwrap();
    self.prev = fetch_obj.context();
    let n_bytes = head.len() + payload.as_ref().map_or(0, Bytes::len);
    match self.client.write_stream_object_parts(&self.control.stream_id, object.object_id, head, payload, self.stream.clone()).await {
      Ok(()) => {
        crate::server::cache_stats::sent(self.client.connection_id, self.relay_track_id, from_cache, n_bytes);
        self.objects += 1;
        true
      }
      Err(e) => {
        error!("handle_fetch_messages | Error writing object to stream: {:?}", e);
        false
      }
    }
  }
}

pub async fn handle(
  client: Arc<MOQTClient>,
  stream_handler: &mut ControlStreamHandler,
  msg: ControlMessage,
  context: Arc<SessionContext>,
  received_ms: u64,
) -> Result<(), TerminationCode> {
  match msg {
    ControlMessage::Fetch(m) => {
      info!("received Fetch message: {:?}", m);
      let fetch = *m;
      let request_id = fetch.clone().request_id;

      {
        let req = FetchRequest {
          original_request_id: request_id,
          requested_by: client.connection_id,
          fetch_request: fetch.clone(),
          track_alias: 0,
        };

        client
          .incoming_fetch_requests
          .write()
          .await
          .insert(request_id, req.clone());
        client
          .inbound_requests
          .write()
          .insert(request_id, PendingRequest::Fetch(req));
      }

      // Reserved namespaces are resolved locally and never forwarded upstream.
      if let Some(props) = &fetch.standalone_fetch_props
        && let Some(reason) = crate::server::utils::reserved_namespace_rejection(
          &props.track_namespace,
          &props.track_name,
        )
      {
        info!("Rejecting FETCH for reserved namespace: {}", reason);
        send_request_error(
          client.clone(),
          request_id,
          RequestErrorCode::DoesNotExist,
          ReasonPhrase::try_new(reason.to_string()).unwrap(),
        )
        .await;
        return Ok(());
      }

      // Resolves the fetch target. The bool is `rejected`: true when a
      // REQUEST_ERROR was already sent, so the caller must stop without also
      // sending DoesNotExist.
      let fn_ = async {
        if let Some(joining_fetch_props) = fetch.clone().joining_fetch_props {
          let sub_request_id = joining_fetch_props.joining_request_id;

          // Resolve the associated subscription regardless of how it was created
          // (SUBSCRIBE, PUBLISH/PUBLISH_OK or REQUEST_UPDATE).
          let Some((track_lock, subscription)) = context
            .track_manager
            .find_subscription_by_request_id(client.connection_id, sub_request_id)
            .await
          else {
            error!(
              "handle_fetch_messages | Joining fetch subscription not found: request_id={}",
              sub_request_id
            );
            return (None, None, None, false);
          };

          // A Joining Fetch is only permitted when the associated subscription
          // has Forward State 1. REQUEST_UPDATE keeps this state current, so
          // reading it here already reflects any processed update.
          if !subscription.read().await.is_forwarding().await {
            warn!(
              "handle_fetch_messages | Joining fetch on non-forwarding subscription {}; INVALID_RANGE",
              sub_request_id
            );
            send_request_error(
              client.clone(),
              request_id,
              RequestErrorCode::InvalidRange,
              ReasonPhrase::try_new(String::from(
                "Joining fetch requires a forwarding subscription",
              ))
              .unwrap(),
            )
            .await;
            return (None, None, None, true);
          }

          let track = track_lock.read().await;
          let largest_location = track.largest_location.read().await;

          if largest_location.group < joining_fetch_props.joining_start {
            error!(
              "handle_fetch_messages | Joining fetch start location is larger than the track's largest location: {:?} {:?}",
              largest_location, joining_fetch_props.joining_start
            );
            send_request_error(
              client.clone(),
              request_id,
              RequestErrorCode::InvalidRange,
              ReasonPhrase::try_new(String::from("Invalid range")).unwrap(),
            )
            .await;
            return (None, None, None, true);
          }

          let start_group = if fetch.fetch_type == FetchType::RelativeFetch {
            largest_location.group - joining_fetch_props.joining_start
          } else {
            joining_fetch_props.joining_start
          };

          let start_location = Location::new(start_group, 0);
          let end_location = Location::new(largest_location.group, largest_location.object + 1);
          (
            Some(track_lock.clone()),
            Some(start_location),
            Some(end_location),
            false,
          )
        } else {
          // standalone fetch
          let props = fetch.standalone_fetch_props.clone().unwrap();

          // let's see whether the track is in the cache
          let track = context.track_manager.get_track(&props.full_track_name()).await;

          if let Some(track) = track {
            (
              Some(track),
              Some(props.start_location.clone()),
              Some(props.end_location.clone()),
              false,
            )
          } else {
            (None, None, None, false)
          }
        }
      };

      let (track, start_location, end_location, rejected) = fn_.await;

      // A REQUEST_ERROR was already sent during resolution; stop here.
      if rejected {
        return Ok(());
      }

      // What the relay answers itself and what it passes on. A Standalone FETCH whose range the relay holds no object
      // of (no state for the track, or nothing published at or after Start) is DOES_NOT_EXIST or INVALID_RANGE only
      // without a publisher of the track or of its namespace; with one it is passed on, as a SUBSCRIBE would be
      // (draft-18 §9.5, §10.12.3). A FETCH passed on runs the delivery loop over a track that lives for this FETCH
      // alone and is not registered: its empty cache sends the loop upstream once, for exactly the request; nothing
      // is kept (a later SUBSCRIBE still finds no track and is forwarded); and the requester's answer is the
      // publisher's (its FETCH_OK with the track's real end, or its error), sent when it comes.
      let (track, start_location, end_location, passed_on) = match (&fetch.standalone_fetch_props, track) {
        // a Joining FETCH resolved its range above
        (None, Some(track)) => (track, start_location.unwrap(), end_location.unwrap(), false),
        (Some(asked), track) => {
          let largest = match &track {
            Some(t) => t.read().await.largest_object().await,
            None => None,
          };
          let (start, end) = (asked.start_location.clone(), asked.end_location.clone());
          match (resolve_standalone_fetch_range(start.clone(), end.clone(), largest.clone()), track) {
            (Ok(clamped), Some(track)) => (track, start, clamped, false),
            (Err(FetchRangeError::ProtocolViolation), _) => {
              warn!(
                "FETCH request {}: End {:?} precedes Start {:?}; closing session (PROTOCOL_VIOLATION)",
                request_id, end, start
              );
              return Err(TerminationCode::ProtocolViolation);
            }
            _ if has_publisher(&context, &asked.full_track_name()).await => {
              let passing = Track::new(
                context.track_manager.generate_relay_track_id(),
                asked.full_track_name(),
                context.server_config,
                TrackStatus::Confirmed { subscribe_parameters: vec![] },
              );
              (Arc::new(tokio::sync::RwLock::new(passing)), start, end, true)
            }
            (_, track) => {
              let (code, why) = match track {
                Some(_) => (RequestErrorCode::InvalidRange, "Invalid range"),
                None => (RequestErrorCode::DoesNotExist, "Track does not exist"),
              };
              warn!("FETCH request {}: {:?} (start {:?}, end {:?}, largest {:?})", request_id, code, start, end, largest);
              send_request_error(client.clone(), request_id, code, ReasonPhrase::try_new(String::from(why)).unwrap()).await;
              return Ok(());
            }
          }
        }
        (None, None) => {
          let why = ReasonPhrase::try_new(String::from("Track does not exist")).unwrap();
          send_request_error(client.clone(), request_id, RequestErrorCode::DoesNotExist, why).await;
          return Ok(());
        }
      };

      info!("handle_fetch_messages | Fetching objects from {:?} to {:?}", start_location, end_location);

      {
        let track_read = track.read().await;

        if let Some(PendingRequest::Fetch(req)) = client.inbound_requests.write().get_mut(&request_id) {
          req.track_alias = track_read.relay_track_id;
        }
        let mut fetches = client.incoming_fetch_requests.write().await;
        if let Some(req) = fetches.get_mut(&request_id) {
          req.track_alias = track_read.relay_track_id;
        }
      }

      // Send FetchOk on the request stream before delivering objects.
      if !passed_on {
        let fetch_ok = FetchOk::new(false, end_location.clone(), vec![], vec![]);
        stream_handler
          .send(&ControlMessage::FetchOk(Box::new(fetch_ok)))
          .await?;
      }

      // What the requester's cancel or REQUEST_UPDATE acts on, registered before the first object can leave
      let (cancel_tx, mut cancel_rx) = watch::channel(FetchStop::Running);
      let control = {
        let track_read = track.read().await;
        let header_info = HeaderInfo::Fetch { header: FetchHeader::new(request_id), fetch_request: fetch.clone() };
        Arc::new(FetchControl {
          stop: cancel_tx,
          subscriber_priority: AtomicU8::new(fetch.subscriber_priority()),
          publisher_priority: AtomicU8::new(128),
          group_order: fetch.group_order(),
          group: start_location.group,
          stream_id: build_stream_id(track_read.relay_track_id, &header_info),
          track: track_read.full_track_name.to_string(),
        })
      };
      client.fetch_controls.write().await.insert(request_id, control.clone());
      client.log_priority(received_ms, &control.track, fetch.subscriber_priority(), None);

      tokio::spawn(async move {
        let track_read = track.read().await;

        let stream_id = control.stream_id.clone();
        let mut out = FetchStream {
          client: client.clone(),
          control: control.clone(),
          relay_track_id: track_read.relay_track_id,
          header: FetchHeader::new(request_id).serialize().unwrap(),
          stream: None,
          prev: None,
          objects: 0,
        };
        let mut upstream_gap_count: u64 = 0;
        let mut stop_reason = FetchStop::Running;
        // the requester's answer: FETCH_OK (sent above unless the FETCH is passed on) or REQUEST_ERROR
        let (mut fetch_ok_sent, mut refused) = (!passed_on, false);
        let mut group_id = start_location.group;

        while group_id <= end_location.group && stop_reason == FetchStop::Running {
          let reason = *cancel_rx.borrow();
          if reason != FetchStop::Running {
            info!(
              "handle_fetch_messages | Fetch stopped ({:?}) for request_id: {}",
              reason, request_id
            );
            stop_reason = reason;
            break;
          }

          if let Some(group_objects) = track_read.cache.get_group(group_id).await {
            info!(
              "[FETCH-SOURCE] request_id={} track={:?} group_id={} => CACHE HIT",
              request_id, track_read.full_track_name, group_id
            );
            // === CACHE HIT ===
            // copied out, payloads are shared buffers: the group's lock is not held across the writes
            let objects: Vec<FetchObjectPayload> = group_objects
              .read()
              .await
              .iter()
              .filter(|o| in_fetch_range(&Location::new(group_id, o.object_id), &start_location, &end_location))
              .cloned()
              .collect();
            for object in &objects {
              // the requester's cancel takes effect at the next object, not at the next group
              stop_reason = *cancel_rx.borrow();
              if stop_reason != FetchStop::Running {
                break;
              }
              if !out.send(object, true).await {
                stop_reason = FetchStop::Cancelled; // the requester's stream is gone: as if it had left
                break;
              }

              if context.server_config.enable_object_logging {
                let sending_time = crate::server::utils::passed_time_since_start();
                if let Ok(fetch_object) = moqtail::model::data::object::Object::try_from_fetch(
                  object.clone(),
                  track_read.relay_track_id,
                ) {
                  track_read
                    .object_logger
                    .log_fetch_object(
                      track_read.relay_track_id,
                      context.connection_id,
                      request_id,
                      &fetch_object,
                      true,
                      sending_time,
                    )
                    .await;
                }
              }

            }
            group_id += 1;
          } else {
            // === CACHE MISS ===
            // Scan ahead to find contiguous gap [gap_start .. gap_end]
            let gap_start: u64 = group_id;
            // a FETCH passed on has nothing cached: one gap, the whole request (its End may be any group number)
            let mut gap_end = if passed_on { end_location.group } else { group_id };
            while gap_end < end_location.group
              && track_read.cache.get_group(gap_end + 1).await.is_none()
            {
              gap_end += 1;
            }

            info!(
                "[FETCH-SOURCE] request_id={} track={:?} groups [{}..{}] => CACHE MISS, requesting from upstream",
                request_id, track_read.full_track_name, gap_start, gap_end
            );

            let max_upstream_fetch_gaps = context.server_config.max_upstream_fetch_gaps;
            if upstream_gap_count >= max_upstream_fetch_gaps {
              warn!(
                "handle_fetch_delivery | Reached max upstream fetch gap limit ({}), skipping gap at group {}",
                max_upstream_fetch_gaps, gap_start
              );
              match gap_end.checked_add(1) {
                Some(next) => group_id = next,
                None => break,
              }
              continue;
            }
            upstream_gap_count += 1;

            // Issue upstream fetch for the gap
            let upstream_rx = send_upstream_fetch_for_range(
              &client,
              &context,
              &track_read,
              &fetch.parameters,
              // A track with state caches what comes back and takes a group in its cache as complete: whole groups.
              // One without state keeps nothing: exactly the request.
              if passed_on { start_location.clone() } else { Location::new(gap_start, 0) },
              if passed_on { end_location.clone() } else { Location::new(gap_end, 0) },
            )
            .await;

            if let Some((relay_request_id, upstream_publisher, mut rx)) = upstream_rx {
              let timeout = context.server_config.upstream_fetch_timeout;
              let mut closed = false; // the publisher's object stream ended
              loop {
                tokio::select! {
                  result = tokio::time::timeout(timeout, rx.recv()) => {
                    match result {
                      Ok(Some(UpstreamFetchEvent::Ok(ok))) => {
                        if !fetch_ok_sent {
                          let ok = FetchOk::new(ok.end_of_track, ok.end_location, vec![], ok.track_properties);
                          client.send_response(request_id, ControlMessage::FetchOk(Box::new(ok))).await;
                          fetch_ok_sent = true;
                        }
                        if closed {
                          break;
                        }
                      }
                      Ok(Some(UpstreamFetchEvent::Object(object))) => {
                        // the requester gets its range only: whole groups were asked for the cache
                        if !in_fetch_range(&Location::new(object.group_id, object.object_id), &start_location, &end_location) {
                          continue;
                        }
                        if !out.send(&object, false).await {
                          stop_reason = FetchStop::Cancelled; // the requester's stream is gone: as if it had left
                          break;
                        }

                        if context.server_config.enable_object_logging {
                          let sending_time = crate::server::utils::passed_time_since_start();
                          if let Ok(fetch_object) = moqtail::model::data::object::Object::try_from_fetch(
                            object.clone(),
                            track_read.relay_track_id,
                          ) {
                            track_read
                              .object_logger
                              .log_fetch_object(
                                track_read.relay_track_id,
                                context.connection_id,
                                request_id,
                                &fetch_object,
                                true,
                                sending_time,
                              )
                              .await;
                          }
                        }

                      }
                      Ok(Some(UpstreamFetchEvent::StreamClosed)) => {
                        closed = true;
                        if fetch_ok_sent {
                          break;
                        }
                      }
                      Ok(Some(UpstreamFetchEvent::Error(code, e))) => {
                        warn!(
                          "handle_fetch_messages | Upstream fetch error for gap [{}, {}]: {:?} {}",
                          gap_start, gap_end, code, e
                        );
                        if !fetch_ok_sent {
                          let why = ReasonPhrase::try_new(e).unwrap_or_else(|_| ReasonPhrase::try_new(String::new()).unwrap());
                          send_request_error(client.clone(), request_id, code, why).await;
                          refused = true;
                        }
                        stop_reason = FetchStop::UpstreamFailed;
                        break;
                      }
                      Ok(None) => {
                        break;
                      }
                      Err(_) => {
                        warn!(
                          "handle_fetch_messages | Upstream fetch timed out for gap [{}, {}]",
                          gap_start, gap_end
                        );
                        stop_reason = FetchStop::UpstreamFailed;
                        break;
                      }
                    }
                  }
                  _ = cancel_rx.changed() => {
                    let reason = *cancel_rx.borrow();
                    info!(
                      "handle_fetch_messages | Fetch stopped ({:?}) during upstream fetch for request_id: {}",
                      reason, request_id
                    );
                    stop_reason = reason;
                    break;
                  }
                }
              }

              forget_upstream_fetch(&context, &upstream_publisher, relay_request_id).await;
            }

            match gap_end.checked_add(1) {
              Some(next) => group_id = next,
              None => break,
            }
          }
        }

        // A FETCH passed on that got no answer: the publisher did not answer in time (TIMEOUT), or left before it was
        // asked (DOES_NOT_EXIST). Not after the requester's own cancel.
        if !fetch_ok_sent && !refused && matches!(stop_reason, FetchStop::Running | FetchStop::UpstreamFailed) {
          let (code, why) = match stop_reason {
            FetchStop::UpstreamFailed => (RequestErrorCode::Timeout, "no answer from the publisher"),
            _ => (RequestErrorCode::DoesNotExist, "no publisher of the track"),
          };
          send_request_error(client.clone(), request_id, code, ReasonPhrase::try_new(String::from(why)).unwrap()).await;
          refused = true;
          stop_reason = FetchStop::UpstreamFailed;
        }

        if stop_reason != FetchStop::Running {
          // A requester that holds a FETCH_OK waits for the stream: after a failed upstream FETCH it gets one, reset.
          if stop_reason == FetchStop::UpstreamFailed && !refused {
            out.open(128).await;
          }
          control.reset_stream(&client).await;
          info!("handle_fetch_messages | fetch stream stopped ({:?}): {:?}", stop_reason, &stream_id);
        } else if out.objects > 0 || out.open(128).await {
          // (an empty range: the header alone, then FIN.) WebTransport's finish returns only when the requester has
          // acknowledged the whole stream, and the stream is locked that long: there it leaves the map first, so a
          // priority update or a cancel does not wait for it; neither reaches the queue any more.
          if client.transport_kind == TransportKind::WebTransport {
            client.remove_stream_by_stream_id(&stream_id).await;
          }
          if let Some(the_stream) = &out.stream
            && let Err(e) = the_stream.lock().await.finish().await
            && *control.stop.borrow() == FetchStop::Running // not a stream the requester's cancel just reset
          {
            error!("handle_fetch_messages | Error closing stream: {:?}", e);
          }
        }

        // The delivery is done. The request and its control stay until the request's stream ends (`cancel_fetch`): a
        // REQUEST_UPDATE that crosses the last object is answered, not taken for an unknown request (which closes the
        // session), and re-prioritises what QUIC still holds of the stream.
        client.incoming_fetch_requests.write().await.remove(&request_id);
      });

      Ok(())
    }
    ControlMessage::RequestUpdate(m) => {
      // A new SUBSCRIBER_PRIORITY re-prioritises the FETCH's stream (draft-18 §10.2.7), as a subscription's.
      let control = client.fetch_controls.read().await.get(&m.existing_request_id).cloned();
      let priority = MessageParameter::subscriber_priority(&m.parameters);
      if let (Some(control), Some(priority)) = (control, priority) {
        let taken_ms = moqtail::log::epoch_ms();
        control.subscriber_priority.store(priority, Ordering::Relaxed);
        // None: no stream yet, it opens with this priority
        let seen_ms = client.set_stream_priority(&control.stream_id, &control.stream_id.get_stream_id(), control.stream_priority()).await;
        let waits = UpdateWaits { taken_ms, seen_ms, sorted_ms: seen_ms.map(|_| moqtail::log::epoch_ms()) };
        client.log_priority(received_ms, &control.track, priority, Some(waits));
      }
      // exactly one answer (draft-18 §10.9), also when the FETCH has ended and nothing is left to change
      let _ = stream_handler.send_impl(&RequestOk::new(vec![])).await;
      Ok(())
    }
    _ => {
      // no-op
      Ok(())
    }
  }
}

/// The FETCH's request stream was reset or closed: the serving task stops at its next object, the data stream is reset
/// (draft-18 §10.12; also when every object is written and part of them still queued), the request leaves the client's maps.
pub(crate) async fn cancel_fetch(client: Arc<MOQTClient>, request_id: u64) {
  let control = client.fetch_controls.write().await.remove(&request_id);
  client.inbound_requests.write().remove(&request_id);
  client.incoming_fetch_requests.write().await.remove(&request_id);
  if let Some(control) = control {
    let _ = control.stop.send(FetchStop::Cancelled); // before the reset: `FetchStream::open` resets a stream opened after it
    control.reset_stream(&client).await;
    info!("Cancelled fetch delivery for request_id: {}", request_id);
  }
}

/// Whether an object is in a FETCH's range: from Start to End, where End's object is the last one plus 1, or 0 for
/// the whole End group (draft-18 §10.12.2).
fn in_fetch_range(at: &Location, start: &Location, end: &Location) -> bool {
  at >= start && (at.group < end.group || (at.group == end.group && (end.object == 0 || at.object < end.object)))
}

/// Drops the relay's state of an upstream FETCH that ended or could not be sent.
pub(crate) async fn forget_upstream_fetch(context: &SessionContext, publisher: &MOQTClient, relay_request_id: u64) {
  context.upstream_fetch_senders.write().await.remove(&relay_request_id);
  context.relay_pending_requests.write().await.remove(&relay_request_id);
  publisher.outgoing_fetch_requests.write().await.remove(&relay_request_id);
}

/// Send an upstream Fetch to the publisher for the range [start_location, end_location) of a track (Standalone FETCH
/// locations: an end object of 0 means the whole end group).
/// Returns the relay request ID, the publisher client, and an mpsc::Receiver through which
/// upstream objects will be forwarded.
/// Also used by a late SUBSCRIBE whose cached range has gaps (subscribe_handler::refill_cache_gaps).
pub(crate) async fn send_upstream_fetch_for_range(
  client: &Arc<MOQTClient>,
  context: &Arc<SessionContext>,
  track_read: &Track,
  parameters: &[moqtail::model::parameter::message_parameter::MessageParameter],
  start_location: Location,
  end_location: Location,
) -> Option<(u64, Arc<MOQTClient>, mpsc::Receiver<UpstreamFetchEvent>)> {
  let publisher = {
    let m = context.client_manager.read().await;
    match m
      .get_publisher_by_full_track_name(&track_read.full_track_name)
      .await
    {
      Some(p) => Some(p),
      None => {
        m.get_publisher_by_announced_track_namespace(&track_read.full_track_name.namespace)
          .await
      }
    }
  };
  let publisher = match publisher {
    Some(p) => p,
    None => {
      info!(
        "send_upstream_fetch_for_range | No publisher found for {:?}",
        &track_read.full_track_name
      );
      return None;
    }
  };

  let relay_request_id = crate::server::session::Session::get_next_relay_request_id(
    context.relay_next_request_id.clone(),
  )
  .await;

  let standalone_props = moqtail::model::control::fetch::StandaloneFetchProps {
    track_namespace: track_read.full_track_name.namespace.clone(),
    track_name: track_read.full_track_name.name.clone(),
    start_location,
    end_location,
  };
  let upstream_fetch = Fetch::new_standalone(
    relay_request_id,
    standalone_props,
    parameters.to_vec(),
  );

  let (upstream_tx, upstream_rx) = mpsc::channel(UPSTREAM_FETCH_CHANNEL_CAPACITY);
  let reply_tx = upstream_tx.clone();

  {
    let req = FetchRequest {
      original_request_id: relay_request_id,
      requested_by: client.connection_id,
      fetch_request: upstream_fetch.clone(),
      track_alias: track_read.relay_track_id, // the track the reply fills, if it is still registered then (session.rs)
    };
    publisher
      .outgoing_fetch_requests
      .write()
      .await
      .insert(relay_request_id, req.clone());
    context
      .relay_pending_requests
      .write()
      .await
      .insert(relay_request_id, PendingRequest::Fetch(req));
    context
      .upstream_fetch_senders
      .write()
      .await
      .insert(relay_request_id, upstream_tx);
  }

  // A request goes on its own bidirectional stream; the publisher reads only
  // those, so a FETCH queued on the control stream is never seen.
  let (send, recv) = match publisher.connection.open_bi().await {
    Ok(streams) => streams,
    Err(e) => {
      error!("send_upstream_fetch_for_range | Failed to open upstream fetch stream: {:?}", e);
      forget_upstream_fetch(context, &publisher, relay_request_id).await;
      return None;
    }
  };
  let mut upstream = ControlStreamHandler::new(send, recv).with_peer_id(publisher.connection_id);
  if let Err(e) = upstream
    .send(&ControlMessage::Fetch(Box::new(upstream_fetch)))
    .await
  {
    error!("send_upstream_fetch_for_range | Failed to send upstream FETCH: {:?}", e);
    forget_upstream_fetch(context, &publisher, relay_request_id).await;
    return None;
  }
  // Objects arrive on a uni stream (routed via upstream_fetch_senders); this
  // task only reads the response and keeps the request stream open until the
  // publisher closes it.
  tokio::spawn(async move {
    match upstream.next_message().await {
      Ok(ControlMessage::FetchOk(ok)) => {
        info!("send_upstream_fetch_for_range | Upstream FETCH_OK for request {}", relay_request_id);
        let _ = reply_tx.send(UpstreamFetchEvent::Ok(*ok)).await;
        while upstream.next_message().await.is_ok() {}
      }
      Ok(ControlMessage::RequestError(m)) => {
        let _ = reply_tx
          .send(UpstreamFetchEvent::Error(m.error_code, m.reason_phrase.as_str().to_string()))
          .await;
      }
      Ok(other) => {
        warn!("send_upstream_fetch_for_range | Unexpected upstream response {:?}", other.get_type());
      }
      Err(e) => {
        let _ = reply_tx
          .send(UpstreamFetchEvent::Error(RequestErrorCode::InternalError, format!("{:?}", e)))
          .await;
      }
    }
  });

  Some((relay_request_id, publisher, upstream_rx))
}

/// Whether a connected publisher could still serve Objects for this track, as
/// its origin or via an announced namespace. Used to decide whether an empty
/// local range is authoritative (INVALID_RANGE) or should be fetched upstream.
async fn has_publisher(context: &Arc<SessionContext>, full_track_name: &moqtail::model::data::full_track_name::FullTrackName) -> bool {
  let m = context.client_manager.read().await;
  m.get_publisher_by_full_track_name(full_track_name)
    .await
    .is_some()
    || m
      .get_publisher_by_announced_track_namespace(&full_track_name.namespace)
      .await
      .is_some()
}

async fn send_request_error(
  client: Arc<MOQTClient>,
  request_id: u64,
  error_code: RequestErrorCode,
  reason_phrase: ReasonPhrase,
) {
  // TODO: Implement this later.
  // Draft 16 requires a retry interval. Setting to 0 (no retries) for now.
  let retry_interval = 0;
  let request_error = RequestError::new(error_code, retry_interval, reason_phrase);

  client
    .send_response(
      request_id,
      ControlMessage::RequestError(Box::new(request_error)),
    )
    .await;
  // Remove the request from the client maps on error
  client.inbound_requests.write().remove(&request_id);
  client
    .incoming_fetch_requests
    .write()
    .await
    .remove(&request_id);
}

#[cfg(test)]
mod tests {
  use super::{FetchRangeError, in_fetch_range, resolve_standalone_fetch_range};

  /// A FETCH's stream ranks among the connection's streams by the FETCH's subscriber priority, as a subscription's stream
  /// does; a new priority from REQUEST_UPDATE changes it.
  #[test]
  fn a_fetch_stream_takes_the_priority_of_its_request() {
    use crate::server::subscription::compute_stream_priority;
    use moqtail::model::control::constant::GroupOrder;
    use std::sync::atomic::{AtomicU8, Ordering};
    let fetch = |subscriber_priority: u8| super::FetchControl {
      stop: tokio::sync::watch::channel(super::FetchStop::Running).0,
      subscriber_priority: AtomicU8::new(subscriber_priority),
      publisher_priority: AtomicU8::new(7),
      group_order: GroupOrder::Ascending,
      group: 3,
      stream_id: crate::server::stream_id::StreamId::new_fetch(1, 2),
      track: String::new(),
    };
    let (urgent, late) = (fetch(10), fetch(200));
    assert!(urgent.stream_priority() > late.stream_priority());
    assert_eq!(urgent.stream_priority(), compute_stream_priority(10, 7, GroupOrder::Ascending, 3));
    late.subscriber_priority.store(5, Ordering::Relaxed);
    assert!(late.stream_priority() > urgent.stream_priority());
  }

  #[test]
  fn an_end_object_of_zero_is_the_whole_end_group() {
    let at = |g, o| Location::new(g, o);
    let inside = |g, o, s: (u64, u64), e: (u64, u64)| in_fetch_range(&at(g, o), &at(s.0, s.1), &at(e.0, e.1));
    // objects 10..19 of group 0
    assert_eq!([9, 10, 19, 20].map(|o| inside(0, o, (0, 10), (0, 20))), [false, true, true, false]);
    // from object 90 to the end of group 0; the next group is outside
    assert_eq!([(0, 89), (0, 90), (0, 5000), (1, 0)].map(|(g, o)| inside(g, o, (0, 90), (0, 0))), [false, true, true, false]);
    // groups 1 to 3 whole: the End group counts in full, the one after it does not
    assert_eq!([(0, 7), (1, 0), (2, 9), (3, 0), (3, 9), (4, 0)].map(|(g, o)| inside(g, o, (1, 0), (3, 0))), [false, true, true, true, true, false]);
  }
  use moqtail::model::common::location::Location;

  fn loc(group: u64, object: u64) -> Location {
    Location::new(group, object)
  }

  #[test]
  fn empty_track_is_invalid_range() {
    // A track with no published Objects (largest = None) -> INVALID_RANGE.
    assert_eq!(
      resolve_standalone_fetch_range(loc(0, 0), loc(5, 0), None),
      Err(FetchRangeError::InvalidRange)
    );
  }

  #[test]
  fn start_beyond_largest_is_invalid_range() {
    // Start Location past the Largest Object -> INVALID_RANGE.
    assert_eq!(
      resolve_standalone_fetch_range(loc(10, 0), loc(12, 1), Some(loc(4, 2))),
      Err(FetchRangeError::InvalidRange)
    );
  }

  #[test]
  fn end_before_start_is_protocol_violation() {
    // End Location earlier than Start Location -> PROTOCOL_VIOLATION.
    assert_eq!(
      resolve_standalone_fetch_range(loc(5, 3), loc(5, 1), Some(loc(9, 0))),
      Err(FetchRangeError::ProtocolViolation)
    );
  }

  #[test]
  fn end_beyond_largest_is_clamped() {
    // Requested end overruns published data -> clamp to {Largest.Group, Largest.Object + 1}.
    assert_eq!(
      resolve_standalone_fetch_range(loc(0, 0), loc(100, 0), Some(loc(4, 2))),
      Ok(loc(4, 3))
    );
  }

  #[test]
  fn end_within_published_data_is_unchanged() {
    // Requested end within published data is echoed back verbatim.
    assert_eq!(
      resolve_standalone_fetch_range(loc(0, 0), loc(3, 1), Some(loc(4, 2))),
      Ok(loc(3, 1))
    );
  }
}
