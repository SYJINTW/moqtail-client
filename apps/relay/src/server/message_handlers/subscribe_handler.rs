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

use crate::server::client::MOQTClient;
use crate::server::client::switch_context::SwitchStatus;
use crate::server::session::Session;
use crate::server::session_context::{PendingRequest, SessionContext};
use crate::server::subscription::Subscription;
use crate::server::subscription_manager::AddRefused;
use crate::server::track::{Track, TrackStatus};
use core::result::Result;
use moqtail::model::common::location::Location;
use moqtail::model::control::constant::PublishDoneStatusCode;
use moqtail::model::control::publish_done::PublishDone;
use moqtail::model::control::request_error::RequestError;
use moqtail::model::control::request_ok::RequestOk;
use moqtail::model::control::subscribe::Subscribe;
use moqtail::model::data::full_track_name::FullTrackName;
use moqtail::model::error::RequestErrorCode;
use moqtail::model::error::StreamResetCode;
use moqtail::model::error::TerminationCode;
use moqtail::model::parameter::message_parameter::{
  MessageParameter, MessageParameterVecExt, apply_message_parameter_update,
};
use moqtail::model::property::track_property::has_unsupported_mandatory;
use moqtail::model::{
  common::reason_phrase::ReasonPhrase, control::control_message::ControlMessage,
};
use moqtail::transport::control_stream_handler::ControlStreamHandler;
use moqtail::transport::data_stream_handler::SubscribeRequest;
use std::sync::Arc;
use tokio::sync::{RwLock, oneshot};
use tracing::{debug, error, info, warn};

/// Joins the viewer to the track of `full_track_name`, creating it if needed. Returns the track and whether this call
/// created it. A track closed by the removal of its last subscription (`AddRefused::Closed`) is removed if still
/// mapped and the lookup repeated: each iteration removes that closed track or finds a newer one, so the loop ends. A
/// switch whose old subscription stays is a join; the other refusal (`SameRequest`) is returned, the caller answers
/// with RequestError.
pub(crate) async fn join_track(
  full_track_name: &FullTrackName,
  sub: &Subscribe,
  client: &Arc<MOQTClient>,
  context: &Arc<SessionContext>,
  is_switch: bool,
  initial_status: TrackStatus,
) -> Result<(Arc<RwLock<Track>>, bool), AddRefused> {
  loop {
    let (track_arc, is_creator) = context
      .track_manager
      .get_or_create_track(full_track_name, |relay_track_id| {
        Track::new(relay_track_id, full_track_name.clone(), context.server_config, initial_status.clone())
      })
      .await;
    // a closed track is not refilled
    let added = if !is_creator && track_arc.read().await.is_closed().await {
      Err(AddRefused::Closed)
    } else {
      if !is_creator {
        refill_cache_gaps(client, context, &track_arc, sub).await;
      }
      let track = track_arc.read().await;
      match track.add_subscription(client.clone(), sub.clone(), is_switch).await {
        Ok(subscription) => {
          store_in_client_map(&track, client, full_track_name, &subscription).await;
          Ok(())
        }
        Err(AddRefused::SwitchKept) => Ok(()),
        Err(refused) => Err(refused),
      }
    };
    match added {
      Ok(()) => return Ok((track_arc, is_creator)),
      Err(AddRefused::Closed) => {
        context.track_manager.remove_track_if_current(full_track_name, &track_arc).await;
      }
      Err(refused) => return Err(refused),
    }
  }
}

/// The viewer's map entry of a subscription `add_subscription` just added, then set to what the track holds for the
/// viewer now: an UNSUBSCRIBE of the request, or a newer SUBSCRIBE of the track, that ran in between would otherwise
/// leave a retired subscription in the map, and a later SWITCH from the track would answer ProtocolViolation.
pub(crate) async fn store_in_client_map(
  track: &Track,
  client: &MOQTClient,
  full_track_name: &FullTrackName,
  subscription: &Arc<RwLock<Subscription>>,
) {
  let weak = Arc::downgrade(subscription);
  client.subscriptions.add_subscription(full_track_name.clone(), weak.clone());
  match track.get_subscription(client.connection_id).await {
    Some(current) if !Arc::ptr_eq(&current, subscription) => {
      client.subscriptions.add_subscription(full_track_name.clone(), Arc::downgrade(&current))
    }
    None => {
      client.subscriptions.remove_subscription(full_track_name, &weak);
    }
    Some(_) => {}
  }
}

/// The answer to a SUBSCRIBE that `join_track` refused.
pub(crate) async fn refuse_duplicate(stream_handler: &mut ControlStreamHandler) {
  let reason = ReasonPhrase::try_new("Duplicate subscription".to_string()).unwrap();
  let _ = stream_handler.send_impl(&RequestError::new(RequestErrorCode::DuplicateSubscription, 0, reason)).await;
}

/// A request's subscription leaves its track (`TrackManager::leave_track`) and the viewer's own subscription map.
async fn leave_track_and_client_map(
  client: &MOQTClient,
  context: &SessionContext,
  track_arc: &Arc<RwLock<Track>>,
  full_track_name: &FullTrackName,
  request_id: Option<u64>,
) {
  if let Some(subscription) = context.track_manager.leave_track(track_arc, client.connection_id, request_id).await {
    client.subscriptions.remove_subscription(full_track_name, &Arc::downgrade(&subscription));
  }
}

/// Forward a SUBSCRIBE to the upstream publisher on its own bidirectional request
/// stream, then read the response (and follow-ups) on that stream and dispatch
/// them so the result fans out to the downstream subscribers. Not `ControlStreamHandler::subscribe`: the upstream
/// cancel is registered before the reply arrives, so the last viewer leaving during a slow upstream SUBSCRIBE
/// cancels it at once.
async fn forward_subscribe_upstream(
  publisher: Arc<MOQTClient>,
  new_sub: Subscribe,
  track_arc: Arc<RwLock<Track>>,
  context: Arc<SessionContext>,
) {
  let (send, recv) = match publisher.connection.open_bi().await {
    Ok(streams) => streams,
    Err(e) => {
      error!("Failed to open upstream subscribe stream: {:?}", e);
      return;
    }
  };
  // The response returns on this stream, so correlate it by the relay request id
  // we sent upstream rather than a field in the response.
  let relay_request_id = new_sub.request_id;
  let full_track_name = new_sub.get_full_track_name();
  let mut upstream = ControlStreamHandler::new(send, recv).with_peer_id(publisher.connection_id);
  if let Err(e) = upstream
    .send(&ControlMessage::Subscribe(Box::new(new_sub)))
    .await
  {
    error!("Failed to send upstream SUBSCRIBE: {:?}", e);
    return;
  }

  // Register a cancel signal on the track so the last downstream unsubscribe
  // resets this upstream stream and the publisher observes CANCELLED.
  let (cancel_tx, mut cancel_rx) = oneshot::channel::<()>();
  *track_arc.read().await.upstream_cancel.lock().await = Some(cancel_tx);
  // The last subscriber may have left before the signal was registered
  if track_arc.read().await.is_closed().await {
    upstream.reset_and_stop(StreamResetCode::Cancelled.to_u64());
    return;
  }

  loop {
    tokio::select! {
      biased;
      _ = &mut cancel_rx => {
        info!("Downstream unsubscribed; resetting upstream subscribe stream (CANCELLED)");
        // Break and tear the stream down after the loop: `reset_and_stop`
        // consumes `upstream`, which can't be moved inside the select while the
        // `next_message()` branch borrows it. Reset the send half and stop the
        // recv half with the same CANCELLED code, so the publisher sees a
        // coherent cancellation on both halves rather than a STOP_SENDING(0)
        // (InternalError) emitted when the handler is dropped.
        break;
      }
      msg = upstream.next_message() => {
        match msg {
          Ok(ControlMessage::SubscribeOk(m)) => {
            if let Err(e) =
              handle_subscribe_ok_message(publisher.clone(), relay_request_id, *m, &track_arc, context.clone())
                .await
            {
              error!("Error handling upstream SubscribeOk: {:?}", e);
              return;
            }
          }
          Ok(ControlMessage::RequestError(m)) => {
            let _ = handle_subscribe_error_message(relay_request_id, *m, &track_arc, context.clone()).await;
            return;
          }
          Ok(ControlMessage::PublishDone(m)) => {
            // Upstream is done for this track; relay its PUBLISH_DONE (status and
            // reason verbatim) to the downstream subscribers. It usually arrives
            // coalesced with the upstream stream FIN.
            info!(
              "Upstream PUBLISH_DONE for {:?}: status={:?} reason={}",
              full_track_name,
              m.status_code,
              m.reason_phrase.as_str()
            );
            if let Err(e) = track_arc
              .read()
              .await
              .notify_publish_done(m.status_code, m.reason_phrase.as_str().to_string())
              .await
            {
              error!("Failed to relay upstream PUBLISH_DONE downstream: {:?}", e);
            }
            return;
          }
          Ok(other) => {
            warn!("Unexpected {:?} on upstream subscribe stream", other.get_type());
            let _ = handle_subscribe_error_message(relay_request_id, RequestError::new(RequestErrorCode::InternalError, 0, ReasonPhrase::try_new("Unexpected message on upstream subscription stream".to_string()).unwrap()), &track_arc, context.clone()).await;
            return;
          }
          Err(code) => {
            warn!("Upstream subscribe stream closed with error; resetting: {:?}", code);
            // TODO: is this the right error code to send downstream?
            let _ = handle_subscribe_error_message(relay_request_id, RequestError::new(RequestErrorCode::InternalError, 0, ReasonPhrase::try_new("Upstream subscription failed".to_string()).unwrap()), &track_arc, context.clone()).await;
            return;
          }
        }
      }
    }
  }

  upstream.reset_and_stop(StreamResetCode::Cancelled.to_u64());
}

/// Groups from `start` up to the largest object the relay has received on the track that its cache does not hold
/// (expired or evicted). Before the first object arrived there is nothing to refill: the publisher's own delivery
/// fills the cache, and a FETCH on top of it would put every object into the cache twice.
async fn groups_to_refill(track: &Track, start: Location) -> Vec<u64> {
  let Some(largest) = track.largest_object().await else {
    return Vec::new();
  };
  if start > largest {
    return Vec::new();
  }
  let mut missing = Vec::new();
  for g in start.group..=largest.group {
    if !track.cache.contains_group(g).await {
      missing.push(g);
    }
  }
  missing
}

/// A late subscriber whose absolute start lies inside what the track already delivered is served from the cache
/// (Subscription::new replays it). Groups missing from the cache (expired after the cache TTL, or evicted) are fetched
/// from the publisher first; the replies land in the cache (session.rs, FETCH objects), so the replay then serves
/// everything on the subscription, with its priority. Without this, a joiner after expiry got nothing for those groups.
async fn refill_cache_gaps(
  client: &Arc<MOQTClient>,
  context: &Arc<SessionContext>,
  track_arc: &Arc<tokio::sync::RwLock<Track>>,
  sub: &Subscribe,
) {
  let origin: crate::server::subscription::SubscriptionOrigin = sub.clone().into();
  let state: crate::server::subscription::SubscriptionState = origin.into();
  let Some(start) = state.start_location.filter(|_| state.filter_type == moqtail::model::control::constant::FilterType::AbsoluteStart) else {
    return;
  };
  let missing = {
    let track = track_arc.read().await;
    if !matches!(track.get_status().await, TrackStatus::Confirmed { .. }) {
      return;
    }
    groups_to_refill(&track, start).await
  };
  let mut i = 0;
  while i < missing.len() {
    // contiguous run of missing groups -> one upstream FETCH
    let mut j = i;
    while j + 1 < missing.len() && missing[j + 1] == missing[j] + 1 {
      j += 1;
    }
    let (g0, g1) = (missing[i], missing[j]);
    i = j + 1;
    info!(
      "[DATA-SOURCE] connection_id={} SUBSCRIBE {:?}: groups [{}..{}] not cached, fetching from the publisher",
      context.connection_id, sub.get_full_track_name(), g0, g1
    );
    let sent = {
      let track = track_arc.read().await;
      // no parameters: SUBSCRIBE's (filter, forward) are not valid on a FETCH and the publisher fails to parse it
      super::fetch_handler::send_upstream_fetch_for_range(client, context, &track, &[], g0, g1).await
    };
    let Some((relay_request_id, publisher, mut rx)) = sent else {
      warn!("refill_cache_gaps | could not fetch groups [{}..{}] from the publisher", g0, g1);
      continue;
    };
    let timeout = context.server_config.upstream_fetch_timeout;
    let mut n = 0u64;
    loop {
      match tokio::time::timeout(timeout, rx.recv()).await {
        Ok(Some(crate::server::session_context::UpstreamFetchEvent::Object(_))) => n += 1,
        Ok(Some(crate::server::session_context::UpstreamFetchEvent::Error(e))) => {
          warn!("refill_cache_gaps | upstream fetch error for groups [{}..{}]: {}", g0, g1, e);
          break;
        }
        Ok(Some(crate::server::session_context::UpstreamFetchEvent::StreamClosed)) | Ok(None) => break,
        Err(_) => {
          warn!("refill_cache_gaps | upstream fetch timed out for groups [{}..{}]", g0, g1);
          break;
        }
      }
    }
    info!("refill_cache_gaps | groups [{}..{}]: {} objects fetched into the cache", g0, g1, n);
    context.upstream_fetch_senders.write().await.remove(&relay_request_id);
    context.relay_pending_requests.write().await.remove(&relay_request_id);
    publisher.outgoing_fetch_requests.write().await.remove(&relay_request_id);
  }
}

async fn handle_subscribe_message(
  client: Arc<MOQTClient>,
  stream_handler: &mut ControlStreamHandler,
  sub: Subscribe,
  context: Arc<SessionContext>,
  is_switch: bool,
) -> Result<(), TerminationCode> {
  info!("received Subscribe message: {:?}", sub);
  
  // 新增這段：把 SubscriptionState::from(sub.clone()) 轉出來看初始狀態
  let debug_origin: crate::server::subscription::SubscriptionOrigin = sub.clone().into();
  let debug_state: crate::server::subscription::SubscriptionState = debug_origin.into();
  info!(
    "[DATA-SOURCE] connection_id={} incoming SUBSCRIBE parsed state: filter_type={:?} start_location={:?} is_joining={} forward={}",
    context.connection_id, debug_state.filter_type, debug_state.start_location, debug_state.is_joining, debug_state.forward
  );

  let track_namespace = sub.track_namespace.clone();
  let full_track_name = sub.get_full_track_name();

  // Reserved namespaces are resolved locally and never forwarded upstream.
  if let Some(reason) =
    crate::server::utils::reserved_namespace_rejection(&track_namespace, &sub.track_name)
  {
    info!("Rejecting SUBSCRIBE for reserved namespace: {}", reason);
    let err = RequestError::new(
      RequestErrorCode::DoesNotExist,
      0,
      ReasonPhrase::try_new(reason.to_string()).unwrap(),
    );
    stream_handler.send_impl(&err).await.unwrap();
    return Ok(());
  }

  crate::server::rate_track::note_viewer(&track_namespace, &sub.track_name, &client);
  if crate::server::rate_track::is_rate_request(&track_namespace) {
    return crate::server::rate_track::serve(client, stream_handler, sub, context).await;
  }

  // find who is the publisher
  // first we try with the full track name
  // if not found, we try with the announced track namespace
  // in both cases, the first publisher that satisfies the condition is returned
  // TODO: support multiple publishers
  let publisher = {
    debug!("trying to get the publisher");
    let m = context.client_manager.read().await;
    debug!(
      "client manager obtained, current client id: {}",
      context.connection_id
    );
    match m.get_publisher_by_full_track_name(&full_track_name).await {
      Some(p) => Some(p),
      None => {
        info!(
          "no publisher found for full track name: {:?}",
          &full_track_name
        );
        // same guard: a second read() here would wait behind a queued writer (a joining client's SETUP) forever
        m.get_publisher_by_announced_track_namespace(&track_namespace)
          .await
      }
    }
  };

  let publisher = if let Some(publisher) = publisher {
    publisher.clone()
  } else {
    info!(
      "no publisher found for track namespace: {:?}",
      track_namespace
    );
    // Dump what the relay actually had registered at the miss, so the sent
    // full track name / namespace can be compared against live registrations.
    info!(
      "SUBSCRIBE miss: sent full_track_name={:?} namespace={:?}; registrations:{}",
      full_track_name,
      track_namespace,
      context
        .client_manager
        .read()
        .await
        .dump_registrations()
        .await
    );
    // send RequestError
    let subscribe_error = RequestError::new(
      RequestErrorCode::DoesNotExist,
      0, //TODO: Maybe decide on another retry interval?
      ReasonPhrase::try_new("Unknown track namespace".to_string()).unwrap(),
    );
    stream_handler.send_impl(&subscribe_error).await.unwrap();
    return Ok(());
  };

  let original_request_id = sub.request_id;

  // Atomic get-or-create: first subscriber creates, subsequent ones find existing
  let (track_arc, is_creator) = match join_track(&full_track_name, &sub, &client, &context, is_switch, TrackStatus::Pending).await {
    Ok(joined) => joined,
    Err(refused) => {
      warn!("SUBSCRIBE of {:?} refused: {:?}", full_track_name, refused);
      refuse_duplicate(stream_handler).await;
      return Ok(());
    }
  };
  let track = track_arc.read().await;

  let res: Result<(), TerminationCode> = if is_creator {
    // First subscriber for this track: forward Subscribe to publisher
    info!(
      "First subscriber for track {:?}, forwarding to publisher",
      &full_track_name
    );

    let mut new_sub = sub.clone();
    // Ensure forward=true in parameters
    new_sub
      .subscribe_parameters
      .retain(|p| !matches!(p, MessageParameter::Forward { .. }));
    new_sub
      .subscribe_parameters
      .push(MessageParameter::new_forward(true));
    new_sub.request_id =
      Session::get_next_relay_request_id(context.relay_next_request_id.clone()).await;

    // Store the relay subscribe request mapping before forwarding, so the
    // upstream response can be routed back to this subscription.
    // TODO: we need to add a timeout here or another loop to control expired requests
    let req = SubscribeRequest::new(
      original_request_id,
      context.connection_id,
      sub.clone(),
      Some(new_sub.clone()),
    );
    {
      let mut requests = context.relay_pending_requests.write().await;
      requests.insert(new_sub.request_id, PendingRequest::Subscribe(req.clone()));
    }
    info!(
      "inserted request into relay's pending requests: {:?} with relay's request id: {:?}",
      req, new_sub.request_id
    );

    // Forward SUBSCRIBE upstream on its own bidirectional request stream and read
    // the response there, per the request-stream model.
    let publisher_fwd = publisher.clone();
    let context_fwd = context.clone();
    let track_fwd = track_arc.clone();
    tokio::spawn(async move {
      forward_subscribe_upstream(publisher_fwd, new_sub, track_fwd, context_fwd).await;
    });

    // Do NOT send SubscribeOk yet -- wait for publisher confirmation
    Ok(())
  } else {
    // Subsequent subscriber: track already exists
    let status = track.get_status().await;
    
    info!(
      "[DATA-SOURCE] connection_id={} is a SUBSEQUENT subscriber for track {:?} (relay_track_id={}) — track already exists, no upstream SUBSCRIBE will be sent",
      context.connection_id, full_track_name, track.relay_track_id
    );
    
    match status {
      TrackStatus::Confirmed {
        subscribe_parameters,
      } => {
        info!(
          "Track confirmed, sending SubscribeOk to subscriber {}",
          client.connection_id
        );
        let cached_properties = { track.track_properties.read().await.clone() };
        let largest_loc = {
          let ll = track.largest_location.read().await;
          Location::new(ll.group, ll.object)
        };
        let mut params = subscribe_parameters;
        params.push(MessageParameter::new_largest_object(largest_loc));
        let subscribe_ok = moqtail::model::control::subscribe_ok::SubscribeOk::new(
          track.relay_track_id,
          params,
          cached_properties,
        );
        stream_handler.send_impl(&subscribe_ok).await
      }
      TrackStatus::Pending => {
        info!(
          "Track pending, subscriber {} will wait for confirmation",
          client.connection_id
        );
        let mut pending = track.pending_subscribers.write().await;
        pending.push((sub.request_id, context.connection_id));
        Ok(())
      }
      TrackStatus::Rejected {
        error_code,
        reason_phrase,
      } => {
        info!(
          "Track rejected, sending RequestError to subscriber {}",
          client.connection_id
        );
        let subscribe_error = RequestError::new(
          error_code,
          0, //TODO: Maybe decide on another retry interval?
          reason_phrase,
        );
        stream_handler.send_impl(&subscribe_error).await
      }
    }
  };

  // Store in client's subscribe requests on success
  if res.is_ok() {
    let orig_req = SubscribeRequest::new(original_request_id, context.connection_id, sub, None);
    client.subscribe_requests.write().insert(original_request_id, orig_req.clone());

    // dual bookkeeping here, necessary evil
    client.inbound_requests.write().insert(
      original_request_id,
      PendingRequest::Subscribe(orig_req.clone()),
    );

    debug!(
      "inserted request into client's subscribe requests: {:?}",
      orig_req
    );
  } else {
    error!("error in adding subscription: {:?}", res);
    // the session is closing: the subscription added above must not outlive it
    drop(track);
    leave_track_and_client_map(&client, &context, &track_arc, &full_track_name, Some(original_request_id)).await;
  }
  res
}

async fn handle_subscribe_ok_message(
  // The publisher that sent this SUBSCRIBE_OK; its connection id keys the track alias.
  publisher: Arc<MOQTClient>,
  // The relay request id we sent upstream; this stream identifies the request.
  request_id: u64,
  msg: moqtail::model::control::subscribe_ok::SubscribeOk,
  // The track this request was forwarded for: a delayed answer must not hit a newer track of the same name.
  track_arc: &Arc<RwLock<Track>>,
  context: Arc<SessionContext>,
) -> Result<(), TerminationCode> {
  info!("received SubscribeOk message: {:?}", msg);

  // Look up the relay subscribe request from the unified map
  let sub_request = {
    let requests = context.relay_pending_requests.read().await;
    match requests.get(&request_id).cloned() {
      Some(PendingRequest::Subscribe(m)) => {
        info!("request id is verified: {:?}", request_id);
        m
      }
      Some(_) => {
        warn!(
          "request id matched but wrong type for SubscribeOk: {:?}",
          request_id
        );
        return Ok(());
      }
      None => {
        warn!("request id is not verified: {:?}", request_id);
        return Ok(());
      }
    }
  };

  // SUBSCRIBE_OK with an unsupported mandatory track property. Reuse the
  // RequestError fan-out to cancel and notify downstream subscribers.
  if has_unsupported_mandatory(&msg.track_properties) {
    warn!(
      "SubscribeOk for request {} carries an unsupported mandatory track property; rejecting",
      request_id
    );
    let reason = ReasonPhrase::try_new("Unsupported mandatory track property".to_string())
      .map_err(|_| TerminationCode::InternalError)?;
    let err = RequestError::new(RequestErrorCode::UnsupportedExtension, 0, reason);
    return handle_subscribe_error_message(request_id, err, track_arc, context).await;
  }

  let full_track_name = sub_request.original_subscribe_request.get_full_track_name();

  // The track was closed (its last subscriber left) while the request was in flight
  if track_arc.read().await.is_closed().await {
    info!("SubscribeOk for a closed track {:?}: dropped", &full_track_name);
    return Ok(());
  }

  // Confirm the track with publisher's metadata; capture relay_track_id for SubscribeOk messages
  let relay_track_id = {
    let mut track = track_arc.write().await;
    track
      .confirm(
        publisher.connection_id,
        msg.track_alias,
        msg.subscribe_parameters.clone(),
        msg.track_properties.clone(),
      )
      .await;
    track.relay_track_id
  };

  // Register the publisher's alias for data stream routing
  context
    .track_manager
    .add_track_alias(
      publisher.connection_id,
      msg.track_alias,
      full_track_name.clone(),
    )
    .await;

  // Send SubscribeOk to the FIRST subscriber (the creator)
  {
    let subscriber = {
      let mngr = context.client_manager.read().await;
      mngr.get(sub_request.requested_by).await
    };
    if let Some(subscriber) = subscriber {
      let cached_properties = {
        let track = track_arc.read().await;
        track.track_properties.read().await.clone()
      };
      let subscribe_ok = moqtail::model::control::subscribe_ok::SubscribeOk::new(
        relay_track_id,
        msg.subscribe_parameters.clone(),
        cached_properties,
      );
      info!(
        "sending SubscribeOk to creator subscriber: {:?}",
        subscriber.connection_id
      );
      let delivered = subscriber
        .send_response(
          sub_request.original_request_id,
          ControlMessage::SubscribeOk(Box::new(subscribe_ok)),
        )
        .await;
      if !delivered {
        warn!(
          "no request stream for creator subscriber request {}",
          sub_request.original_request_id
        );
      }
    } else {
      warn!(
        "creator subscriber not found: {:?}",
        sub_request.requested_by
      );
    }
  }

  // Send SubscribeOk to ALL pending subscribers
  {
    let track = track_arc.read().await;
    let pending = {
      let mut pending = track.pending_subscribers.write().await;
      std::mem::take(&mut *pending)
    };

    for (subscriber_request_id, subscriber_connection_id) in pending {
      let subscriber = {
        let mngr = context.client_manager.read().await;
        mngr.get(subscriber_connection_id).await
      };
      if let Some(subscriber) = subscriber {
        let cached_properties = {
          let track = track_arc.read().await;
          track.track_properties.read().await.clone()
        };
        let subscribe_ok = moqtail::model::control::subscribe_ok::SubscribeOk::new(
          relay_track_id,
          msg.subscribe_parameters.clone(),
          cached_properties,
        );
        info!(
          "sending SubscribeOk to pending subscriber: {:?}",
          subscriber.connection_id
        );
        let delivered = subscriber
          .send_response(
            subscriber_request_id,
            ControlMessage::SubscribeOk(Box::new(subscribe_ok)),
          )
          .await;
        if !delivered {
          warn!(
            "no request stream for pending subscriber request {}",
            subscriber_request_id
          );
        }
      }
    }
  }

  // Subscription was already added in the Subscribe handler,
  // so we do NOT call add_subscription again here.
  Ok(())
}

/// Cancel a subscription when its SUBSCRIBE request stream is reset or closed.
pub(crate) async fn cancel_subscription(
  client: Arc<MOQTClient>,
  request_id: u64,
  context: &Arc<SessionContext>,
) {
  info!(
    "[UNSUB-TIMING] cancel_subscription called for connection_id={} request_id={} at {:?}",
    context.connection_id, request_id, std::time::Instant::now()
  );
  // find the track alias by using the request id
  let full_track_name = {
    let requests = client.subscribe_requests.read();
    let request = requests.get(&request_id);
    if request.is_none() {
      warn!("request not found for request id: {:?}", request_id);
      return;
    }
    request
      .unwrap()
      .original_subscribe_request
      .get_full_track_name()
  }; // read lock dropped here

  // remove the subscription from the track
  match context.track_manager.get_track(&full_track_name).await {
    Some(track_lock) => {
      // Only this request's own subscription: a newer SUBSCRIBE of the same track by this connection replaced it.
      leave_track_and_client_map(&client, context, &track_lock, &full_track_name, Some(request_id)).await;
    }
    None => {
      warn!("Subscription cancel: Track {:?} already removed.", full_track_name);
      client.subscriptions.remove_if_dropped(&full_track_name);
    }
  }

  // Remove the request from the client's request map so it doesn't leak
  {
    client.subscribe_requests.write().remove(&request_id);
    client.inbound_requests.write().remove(&request_id);

    debug!(
      "Cleaned up client subscribe request {} on cancel",
      request_id
    );
  }
}

pub async fn handle_request_update(
  client: Arc<MOQTClient>,
  stream_handler: &mut ControlStreamHandler,
  update_msg: moqtail::model::control::request_update::RequestUpdate,
  context: Arc<SessionContext>,
  received_ms: u64,
) -> Result<(), TerminationCode> {
  let existing_req_id = update_msg.existing_request_id;

  let full_track_name = {
    let mut client_requests = client.subscribe_requests.write();
    match client_requests.get_mut(&existing_req_id) {
      Some(req) => {
        apply_message_parameter_update(
          &mut req.original_subscribe_request.subscribe_parameters,
          update_msg.parameters.clone(),
        );
        req.original_subscribe_request.get_full_track_name()
      }
      None => {
        warn!(
          "RequestUpdate existing_request_id {} is not a valid Subscribe request for this client",
          existing_req_id
        );
        return Err(TerminationCode::ProtocolViolation);
      }
    }
  };

  {
    let mut inbound = client.inbound_requests.write();
    if let Some(PendingRequest::Subscribe(req)) = inbound.get_mut(&existing_req_id) {
      apply_message_parameter_update(
        &mut req.original_subscribe_request.subscribe_parameters,
        update_msg.parameters.clone(),
      );
    }
  }

  // 2. Get the track instance
  let track_lock = context.track_manager.get_track(&full_track_name).await;

  if track_lock.is_none() {
    warn!("Track not found for track name: {:?}", full_track_name);
    return Err(TerminationCode::ProtocolViolation);
  }

  let track_arc = track_lock.unwrap();

  // Apply the update, releasing the track/sub read locks before responding or
  // terminating so termination can take the track write lock.
  let update_result = {
    // The connection's subscription of this track may already belong to a newer request
    let subscription = track_arc.read().await.get_subscription_of(client.connection_id, existing_req_id).await;
    match subscription {
      Some(subscription) => Some(subscription.read().await.update_subscription(update_msg, received_ms).await),
      None => None,
    }
  };

  match update_result {
    Some(Ok(())) => {
      info!(
        "Subscription updated successfully for track: {:?}",
        full_track_name
      );
      let ok_msg = RequestOk::new(vec![]);
      let _ = stream_handler.send_impl(&ok_msg).await;
    }
    Some(Err(e)) => {
      error!(
        "Subscription update failed for track: {:?}, error: {:?}",
        full_track_name, e
      );

      let err_msg = RequestError::new(
        RequestErrorCode::InternalError,
        0,
        ReasonPhrase::try_new(format!("Update failed: {:?}", e))
          .unwrap_or_else(|_| ReasonPhrase::try_new("Update failed".to_string()).unwrap()),
      );
      let _ = stream_handler.send_impl(&err_msg).await;

      // A failed update terminates the subscription with PUBLISH_DONE(UPDATE_FAILED).
      let stream_count = match track_arc.read().await.get_subscription_of(client.connection_id, existing_req_id).await {
        Some(sub) => sub.read().await.opened_stream_count(),
        None => 0,
      };
      let done = PublishDone::new(
        existing_req_id,
        PublishDoneStatusCode::UpdateFailed,
        stream_count,
        ReasonPhrase::try_new("REQUEST_UPDATE failed".to_string()).unwrap(),
      );
      let _ = stream_handler.send_impl(&done).await;

      leave_track_and_client_map(&client, &context, &track_arc, &full_track_name, Some(existing_req_id)).await;
    }
    None => {
      warn!(
        "No active subscription found for client {} on track {:?}",
        client.connection_id, full_track_name
      );

      let err_msg = RequestError::new(
        RequestErrorCode::DoesNotExist,
        0,
        ReasonPhrase::try_new("Subscription not found".to_string()).unwrap(),
      );
      let _ = stream_handler.send_impl(&err_msg).await;
    }
  }

  Ok(())
}
async fn handle_subscribe_error_message(
  // The relay request id we sent upstream; this stream identifies the request.
  request_id: u64,
  subscribe_error_message: RequestError,
  track_arc: &Arc<RwLock<Track>>,
  context: Arc<SessionContext>,
) -> Result<(), TerminationCode> {
  info!(
    "received RequestError message: {:?}",
    subscribe_error_message
  );
  let msg = subscribe_error_message;

  // Look up and remove the relay subscribe request from the unified map
  let sub_request = {
    let mut requests = context.relay_pending_requests.write().await;
    match requests.remove(&request_id) {
      Some(PendingRequest::Subscribe(m)) => m,
      Some(_) => {
        warn!("RequestError for mismatched request type: {:?}", request_id);
        return Ok(());
      }
      None => {
        warn!("RequestError for unknown request id: {:?}", request_id);
        return Ok(());
      }
    }
  };

  let full_track_name = sub_request.original_subscribe_request.get_full_track_name();

  track_arc
    .read()
    .await
    .reject(msg.error_code, msg.reason_phrase.clone())
    .await;

  // Send RequestError to the FIRST subscriber (the creator)
  {
    let subscriber = {
      let mngr = context.client_manager.read().await;
      mngr.get(sub_request.requested_by).await
    };
    if let Some(subscriber) = subscriber {
      let subscribe_error = RequestError::new(
        msg.error_code,
        0, //TODO: Maybe decide on another retry interval?
        msg.reason_phrase.clone(),
      );
      subscriber
        .send_response(
          sub_request.original_request_id,
          ControlMessage::RequestError(Box::new(subscribe_error)),
        )
        .await;
    }
  }

  // Send RequestError to ALL pending subscribers
  {
    let track = track_arc.read().await;
    let pending = {
      let mut pending = track.pending_subscribers.write().await;
      std::mem::take(&mut *pending)
    };

    for (subscriber_request_id, subscriber_connection_id) in pending {
      let subscriber = {
        let mngr = context.client_manager.read().await;
        mngr.get(subscriber_connection_id).await
      };
      if let Some(subscriber) = subscriber {
        let subscribe_error = RequestError::new(
          msg.error_code,
          0, //TODO: Maybe decide on another retry interval?
          msg.reason_phrase.clone(),
        );
        subscriber
          .send_response(
            subscriber_request_id,
            ControlMessage::RequestError(Box::new(subscribe_error)),
          )
          .await;
      }
    }
  }

  // Remove the pre-created track from TrackManager (if it is still the one mapped)
  context.track_manager.remove_track_if_current(&full_track_name, track_arc).await;

  Ok(())
}

async fn handle_switch_message(
  client: Arc<MOQTClient>,
  stream_handler: &mut ControlStreamHandler,
  switch_message: moqtail::model::control::switch::Switch,
  context: Arc<SessionContext>,
) -> Result<(), TerminationCode> {
  info!("received Switch message: {:?}", switch_message);

  // now different from a normal subscribe, we need to
  // check whether there is a related track to switch from
  let switch_from_name = client
    .subscribe_requests
    .read()
    .get(&switch_message.subscription_request_id)
    .map(|req| (req.original_request_id, req.original_subscribe_request.get_full_track_name()));
  let switch_from_track = match switch_from_name {
    Some((original_request_id, track_name)) => {
      let track = context.track_manager.get_track(&track_name).await;
      match &track {
        Some(_) => info!("found old track request, original request id: {:?}", original_request_id),
        None => warn!("old track not found for track name: {:?}", track_name),
      }
      track
    }
    None => None,
  };

  if switch_from_track.is_none() {
    warn!(
      "no existing track found for switch subscription request id: {:?}",
      switch_message.subscription_request_id
    );
    return Err(TerminationCode::ProtocolViolation);
  }

  let switch_from_track_guard = switch_from_track.unwrap();

  let switch_from_track = switch_from_track_guard.read().await;

  if let Some(sub) = client
    .subscriptions
    .get_subscription(&switch_from_track.full_track_name)
  {
    if sub.upgrade().is_none() {
      warn!(
        "subscription weak reference is dead for track: {:?} subscriber: {}",
        switch_from_track.full_track_name, context.connection_id
      );
      return Err(TerminationCode::ProtocolViolation);
    }

    let mut is_active = false;
    if let Some(sub) = sub.upgrade() {
      let sub = sub.read().await;
      is_active = sub.is_active().await;
    }

    if !is_active {
      warn!(
        "subscription is not active for track: {:?} subscriber: {}",
        switch_from_track.full_track_name, context.connection_id
      );
      return Err(TerminationCode::ProtocolViolation);
    }
  } else {
    warn!(
      "no subscription found for track: {:?} subscriber: {}",
      switch_from_track.full_track_name, context.connection_id
    );
    return Err(TerminationCode::ProtocolViolation);
  }

  let mut switch_params: Vec<MessageParameter> = switch_message
    .subscribe_parameters
    .iter()
    .filter_map(|kvp| MessageParameter::deserialize(kvp).ok())
    .collect();

  switch_params.set_param(MessageParameter::new_forward(true)); // forward always true for switch

  let subscribe = Subscribe::new_latest_object(
    switch_message.request_id,
    switch_message.track_namespace.clone(),
    switch_message.track_name.clone(),
    switch_params,
  );

  let new_full_track_name = subscribe.get_full_track_name();

  if let Err(e) = handle_subscribe_message(
    client.clone(),
    stream_handler,
    subscribe,
    context.clone(),
    true, // is_switch
  )
  .await
  {
    error!("error handling switch subscribe message: {:?}", e);
    Err(e)
  } else {
    info!("switch subscribe message handled successfully");

    // update the switch context
    client
      .switch_context
      .add_or_update_switch_item(new_full_track_name, SwitchStatus::Next)
      .await;

    let switch_from_track_name = switch_from_track.full_track_name.clone();

    client
      .switch_context
      .add_or_update_switch_item(switch_from_track_name, SwitchStatus::Current)
      .await;

    Ok(())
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
    ControlMessage::Subscribe(m) => {
      handle_subscribe_message(client, stream_handler, *m, context, false).await
    }
    ControlMessage::RequestUpdate(m) => {
      handle_request_update(client, stream_handler, *m, context, received_ms).await
    }
    ControlMessage::Switch(m) => handle_switch_message(client, stream_handler, *m, context).await,
    _ => {
      // no-op
      Ok(())
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::server::config::tests::test_config;
  use crate::server::stream_id::StreamId;
  use moqtail::model::data::constant::{ObjectForwardingPreference, ObjectStatus};
  use moqtail::model::data::full_track_name::FullTrackName;
  use moqtail::model::data::object::Object;

  fn new_track() -> Track {
    let config: &'static _ = Box::leak(Box::new(test_config(10)));
    Track::new(1, FullTrackName::try_new("ns", "tile").unwrap(), config, TrackStatus::Pending)
  }

  async fn receive(track: &Track, group: u64, object_id: u64) {
    let object = Object {
      track_alias: 1,
      location: Location::new(group, object_id),
      publisher_priority: 0,
      forwarding_preference: ObjectForwardingPreference::Subgroup,
      subgroup_id: Some(0),
      status: ObjectStatus::Normal,
      properties: None,
      payload: Some(bytes::Bytes::from_static(b"x")),
    };
    track
      .new_subgroup_object(&StreamId::new_subgroup(1, group, Some(0)), &object, None)
      .await
      .unwrap();
  }

  // A joiner arriving after the track was confirmed but before its first object must not FETCH group 0: the objects
  // then arrive live and again by FETCH, and the cache replays both copies to the joiner.
  #[tokio::test]
  async fn no_refill_before_the_first_object() {
    let track = new_track();
    assert_eq!(groups_to_refill(&track, Location::new(0, 0)).await, Vec::<u64>::new());
  }

  #[tokio::test]
  async fn no_refill_while_the_group_is_arriving() {
    let track = new_track();
    for o in 0..3 {
      receive(&track, 0, o).await;
    }
    assert_eq!(groups_to_refill(&track, Location::new(0, 0)).await, Vec::<u64>::new());
  }
}
