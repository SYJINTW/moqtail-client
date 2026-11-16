//! The relay's QUIC rate toward each viewer, published as a MoQ track for the server's edge sender.
//!
//! A viewer announces itself by SUBSCRIBE `edge/<sid>`; the edge sender then subscribes to `rate/<sid>` on the same
//! relay. The relay answers that itself (it is the track's publisher): one object of `predictors::link_rate::LinkRate`
//! every `SAMPLE_INTERVAL`, group 0, one subgroup, none before BBR's first delivery-rate sample (`PathStats::delivery_rate` is `None` until then).
//! The rate is what the viewer connection's congestion controller sends at: the oracle's rate (`rate_probe.rs`), or BBR's own bandwidth estimate (`PathStats::delivery_rate` of the vendored quinn-proto); the object says which
//! (`RateSource`). Only raw-QUIC viewers have a probe.
//! A client asks for its own connection's rate with `rate/self.<id>` (`<id>` unique per client, so the track is its own):
//! the LTS-like client budgets its whole-tile requests with it.
use crate::server::client::MOQTClient;
use crate::server::rate_probe;
use crate::server::session_context::{PendingRequest, SessionContext};
use crate::server::stream_id::StreamId;
use crate::server::track::{Track, TrackStatus};
use bytes::Bytes;
use moqtail::model::common::reason_phrase::ReasonPhrase;
use moqtail::model::common::tuple::{Tuple, TupleField};
use moqtail::model::control::request_error::RequestError;
use moqtail::model::control::subscribe::Subscribe;
use moqtail::model::control::subscribe_ok::SubscribeOk;
use moqtail::model::data::object::Object;
use moqtail::model::data::subgroup_header::SubgroupHeader;
use moqtail::model::data::subgroup_object::SubgroupObject;
use moqtail::model::error::{RequestErrorCode, TerminationCode};
use moqtail::transport::connection::TransportConnection;
use moqtail::transport::control_stream_handler::ControlStreamHandler;
use moqtail::transport::data_stream_handler::{HeaderInfo, SubscribeRequest};
use predictors::link_rate::{LinkRate, RateSource};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use tracing::{info, warn};


/// Namespace a viewer SUBSCRIBEs its data in (`edge/<sid>`, the server's namespace).
const VIEWER_NAMESPACE: &str = "edge";
pub const RATE_NAMESPACE: &str = "rate";
/// Track-name prefix for the subscriber's own connection.
const SELF_PREFIX: &str = "self.";
const SAMPLE_INTERVAL: Duration = Duration::from_millis(100);
const PUBLISHER_PRIORITY: u8 = 128;

/// Viewer connections by the id they subscribe with.
fn viewers() -> &'static Mutex<HashMap<String, Arc<TransportConnection>>> {
  static VIEWERS: OnceLock<Mutex<HashMap<String, Arc<TransportConnection>>>> = OnceLock::new();
  VIEWERS.get_or_init(Default::default)
}

fn is_namespace(namespace: &Tuple, name: &str) -> bool {
  namespace.to_utf8_path().trim_start_matches('/') == name
}

pub fn is_rate_request(namespace: &Tuple) -> bool {
  is_namespace(namespace, RATE_NAMESPACE)
}

/// Remembers which connection serves viewer `<sid>` when it SUBSCRIBEs `edge/<sid>`.
pub fn note_viewer(namespace: &Tuple, track_name: &TupleField, client: &MOQTClient) {
  if is_namespace(namespace, VIEWER_NAMESPACE) {
    viewers().lock().unwrap().insert(track_name.to_string(), client.connection.clone());
  }
}

/// Forgets the closed connection's viewer and probe.
pub fn connection_closed(stable_id: usize) {
  rate_probe::unregister(stable_id);
  viewers().lock().unwrap().retain(|_, c| c.stable_id() != stable_id);
}

/// Answers SUBSCRIBE `rate/<sid>` from the edge sender, or `rate/self.<id>` from a client for its own connection: the
/// first one starts the track and its sampler.
pub async fn serve(
  client: Arc<MOQTClient>,
  stream_handler: &mut ControlStreamHandler,
  sub: Subscribe,
  context: Arc<SessionContext>,
) -> Result<(), TerminationCode> {
  let sid = sub.track_name.to_string();
  let viewer = if sid.starts_with(SELF_PREFIX) { Some(client.connection.clone()) } else { viewers().lock().unwrap().get(&sid).cloned() };
  let probe = viewer.as_ref().and_then(|c| rate_probe::get(c.stable_id()));
  let quic = match viewer.as_deref() {
    Some(TransportConnection::Quic(q)) => Some(q.clone()),
    _ => None,
  };
  let (Some(quic), Some(probe)) = (quic, probe) else {
    warn!("[rate] SUBSCRIBE rate/{}: no raw-QUIC viewer with this id", sid);
    let reason = ReasonPhrase::try_new(format!("no raw-QUIC viewer {sid}")).unwrap();
    let _ = stream_handler.send_impl(&RequestError::new(RequestErrorCode::DoesNotExist, 0, reason)).await;
    return Ok(());
  };

  let full_track_name = sub.get_full_track_name();
  let (track_arc, is_creator) = context
    .track_manager
    .get_or_create_track(&full_track_name, |id| {
      Track::new(id, full_track_name.clone(), context.server_config, TrackStatus::Confirmed { subscribe_parameters: vec![] })
    })
    .await;
  let alias = {
    let track = track_arc.read().await;
    match track.add_subscription(client.clone(), sub.clone(), false).await {
      Ok(subscription) => {
        client.subscriptions.add_subscription(full_track_name.clone(), Arc::downgrade(&subscription)).await;
      }
      Err(_) => warn!("[rate] rate/{}: subscribed twice", sid),
    }
    track.relay_track_id
  };
  stream_handler
    .send_impl(&SubscribeOk::new(alias, vec![], vec![]))
    .await?;
  let request_id = sub.request_id;
  let request = SubscribeRequest::new(request_id, context.connection_id, sub, None);
  client.subscribe_requests.write().await.insert(request_id, request.clone());
  client.inbound_requests.write().await.insert(request_id, PendingRequest::Subscribe(request));

  if is_creator {
    info!("[rate] publishing rate/{} every {:?}", sid, SAMPLE_INTERVAL);
    tokio::spawn(sample(context.clone(), track_arc, full_track_name, alias, quic, probe));
  }
  Ok(())
}

/// Publishes a sample every `SAMPLE_INTERVAL` until the viewer's connection closes or the edge unsubscribes.
async fn sample(
  context: Arc<SessionContext>,
  track_arc: Arc<tokio::sync::RwLock<Track>>,
  full_track_name: moqtail::model::data::full_track_name::FullTrackName,
  alias: u64,
  viewer: wtransport::quinn::Connection,
  probe: Arc<rate_probe::RateProbe>,
) {
  let stream_id = StreamId::new_subgroup(alias, 0, Some(0));
  let header = SubgroupHeader::new_with_explicit_id(alias, 0, 0, Some(PUBLISHER_PRIORITY), true, true, true);
  let t0 = Instant::now();
  let mut tick = tokio::time::interval(SAMPLE_INTERVAL);
  let mut object_id = 0u64;
  loop {
    tick.tick().await;
    let track = track_arc.read().await;
    if viewer.close_reason().is_some() || (object_id > 0 && track.subscriber_count().await == 0) {
      break;
    }
    let stats = viewer.stats();
    let path = stats.path;
    let (bytes_per_s, source) = match probe.bytes_per_s() {
      0 => match path.delivery_rate {
        Some(bits) if bits > 0 => (bits as f64 / 8.0, RateSource::BbrDeliveryRate),
        _ => continue,
      },
      oracle => (oracle as f64, RateSource::Oracle),
    };
    let payload = LinkRate { t_s: t0.elapsed().as_secs_f64(), bytes_per_s, rtt_s: path.rtt.as_secs_f64(), cwnd: path.cwnd, source };
    let object = SubgroupObject { object_id, properties: Some(vec![]), object_status: None, payload: Some(Bytes::copy_from_slice(&payload.encode())) };
    let Ok(object) = Object::try_from_subgroup(object, alias, 0, Some(0), Some(PUBLISHER_PRIORITY)) else { break };
    let header_info = (object_id == 0).then(|| HeaderInfo::Subgroup { header: header.clone() });
    if let Err(e) = track.new_subgroup_object(&stream_id, &object, header_info.as_ref()).await {
      warn!("[rate] {:?}: {:?}", full_track_name, e);
      break;
    }
    object_id += 1;
  }
  let _ = track_arc.read().await.stream_closed(&stream_id).await;
  context.track_manager.remove_track(&full_track_name).await;
}
