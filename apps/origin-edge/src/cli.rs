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

use clap::{Parser, ValueEnum};
use moqtail::model::control::constant::{FetchType, GroupOrder};

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum CliGroupOrder {
  Original,
  Ascending,
  Descending,
}

impl From<CliGroupOrder> for GroupOrder {
  fn from(o: CliGroupOrder) -> Self {
    match o {
      CliGroupOrder::Original => GroupOrder::Original,
      CliGroupOrder::Ascending => GroupOrder::Ascending,
      CliGroupOrder::Descending => GroupOrder::Descending,
    }
  }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum CliJoiningType {
  /// Joining Fetch relative to the Largest group (start = largest - joining_start)
  Relative,
  /// Absolute Joining Fetch (start = joining_start)
  Absolute,
}

impl From<CliJoiningType> for FetchType {
  fn from(t: CliJoiningType) -> Self {
    match t {
      CliJoiningType::Relative => FetchType::RelativeFetch,
      CliJoiningType::Absolute => FetchType::AbsoluteFetch,
    }
  }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum DeliveryMode {
  /// Send/receive objects via unidirectional streams with subgroup headers
  Subgroup,
  /// Send/receive objects via QUIC datagrams
  Datagram,
}

/// How and in which order the publisher sends requested tracks (publish-namespace only).
#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum SendPolicyKind {
  /// Every requested track at the same time, --publisher-priority on all (unchanged testbed)
  #[value(name = "all_at_once")]
  AllAtOnce,
  /// At most 4 tracks in transit; the waiting track with the most urgent subscriber priority goes next
  #[value(name = "in_order")]
  InOrder,
  /// in_order, and among equal subscriber priority, base layers before enhancement layers
  #[value(name = "base_first")]
  BaseFirst,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum Transport {
  /// WebTransport over HTTP/3 (derives an https:// URI from the moqt:// URL)
  WebTransport,
  /// Native QUIC (carries authority/path in Setup Options)
  Quic,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum Command {
  /// Publish objects to a track
  Publish,
  /// Publish a namespace and auto-respond to subscribes with test data
  PublishNamespace,
  /// Subscribe to a track and receive objects
  Subscribe,
  /// Subscribe to all tracks under a namespace prefix (SUBSCRIBE_TRACKS)
  SubscribeTracks,
  /// Fetch specific object ranges from a track
  Fetch,
  /// VCUTS edge: tiles from --upstream, per-subscriber delivery on --server (see edge.rs)
  Edge,
  /// Relay load test: --viewers sessions each SUBSCRIBE --tracks tracks at once, then REQUEST_UPDATE every --interval ms
  /// for --duration s (see subscribe_load.rs)
  SubscribeLoad,
}

#[derive(Parser, Debug)]
#[command(
  name = "moqtail-client",
  author,
  version,
  about = "MOQtail test client"
)]
pub struct Cli {
  /// Command to run (publish, publish-namespace, subscribe, or fetch)
  #[arg(long, short, value_enum)]
  pub command: Command,

  /// Server address (moqt:// URI, e.g. moqt://127.0.0.1:4433/path#type:value)
  #[arg(long, short, default_value = "moqt://127.0.0.1:4433")]
  pub server: String,

  /// Transport to establish the moqt:// session over
  #[arg(long, value_enum, default_value = "web-transport")]
  pub transport: Transport,

  /// Track namespace
  #[arg(long, short, default_value = "moqtail")]
  pub namespace: String,

  /// Track name
  #[arg(long, short = 'T', default_value = "demo")]
  pub track_name: String,

  /// Skip certificate validation (for testing with self-signed certs)
  #[arg(long, default_value_t = false)]
  pub no_cert_validation: bool,

  /// Delivery mode: how objects are sent/received (subgroup streams or QUIC datagrams)
  #[arg(long, value_enum, default_value = "subgroup")]
  pub delivery_mode: DeliveryMode,

  /// Number of groups to send (publish only)
  #[arg(long, default_value_t = 100)]
  pub group_count: u64,

  /// Interval between objects in milliseconds (publish only); between priority updates (subscribe-load)
  #[arg(long, short, default_value_t = 1000)]
  pub interval: u64,

  /// Number of objects per group (publish only)
  #[arg(long, default_value_t = 10)]
  pub objects_per_group: u64,

  /// Stride between object IDs within a group (publish only). >1 leaves gaps in
  /// the object IDs (e.g. 2 emits 0, 2, 4) and sets the Prior Object ID Gap
  /// property so gaps are communicated explicitly.
  #[arg(long, default_value_t = 1)]
  pub object_id_step: u64,

  /// Stride between group IDs (publish only). >1 leaves gaps in the group IDs
  /// (e.g. 2 emits 0, 2, 4) and sets the Prior Group ID Gap property
  /// so gaps are communicated explicitly.
  #[arg(long, default_value_t = 1)]
  pub group_id_step: u64,

  /// Payload size in bytes (publish only)
  #[arg(long, default_value_t = 1200)]
  pub payload_size: usize,

  /// Track alias (publish only, random if not specified)
  #[arg(long)]
  pub track_alias: Option<u64>,

  /// Duration to listen in seconds, 0 = indefinite (subscribe only); bound for every SUBSCRIBE_OK and run length
  /// (subscribe-load)
  #[arg(long, short, default_value_t = 0)]
  pub duration: u64,

  /// Sessions to open (subscribe-load only)
  #[arg(long, default_value_t = 10)]
  pub viewers: usize,

  /// Viewer v connects to 127.0.0.1:(this + v), 0 = all to --server (subscribe-load only)
  #[arg(long, default_value_t = 0)]
  pub viewer_port_base: u16,

  /// Tracks tile_<k>_0_0_0, k < this, each session SUBSCRIBEs (subscribe-load only)
  #[arg(long, default_value_t = 565)]
  pub tracks: usize,

  /// Start group ID (fetch only)
  #[arg(long, default_value_t = 1)]
  pub start_group: u64,

  /// Start object ID (fetch only)
  #[arg(long, default_value_t = 0)]
  pub start_object: u64,

  /// End group ID (fetch only)
  #[arg(long, default_value_t = 5)]
  pub end_group: u64,

  /// End object ID (fetch only)
  #[arg(long, default_value_t = 3)]
  pub end_object: u64,

  /// Cancel the fetch after receiving N objects (fetch only, 0 = no cancel)
  #[arg(long, default_value_t = 0)]
  pub cancel_after: u64,

  /// Subscriber priority 0 (highest) – 255 (lowest) (subscribe only)
  #[arg(long, default_value_t = 128)]
  pub subscriber_priority: u8,

  /// Publisher priority 0 (highest) – 255 (lowest) (publish only)
  #[arg(long, default_value_t = 128)]
  pub publisher_priority: u8,

  #[arg(long, value_enum, default_value = "all_at_once")]
  pub send_policy: SendPolicyKind,

  /// Group order for the track (subscribe only)
  #[arg(long, value_enum, default_value = "ascending")]
  pub group_order: CliGroupOrder,

  /// Additional track to subscribe to for priority testing: "track-name:priority"
  /// e.g. --extra-track demo2:200
  #[arg(long)]
  pub extra_track: Option<String>,

  /// Subscription Forward State (subscribe only). Set false to test that a
  /// joining FETCH against a non-forwarding subscription is rejected.
  #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
  pub forward: bool,

  /// Seconds after subscribing to send a REQUEST_UPDATE setting Forward State 1
  /// (subscribe only, 0 = never). Use with --forward false to test that delivery
  /// resumes after Forward flips 0->1.
  #[arg(long, default_value_t = 0)]
  pub update_forward_after: u64,

  /// After subscribing, issue a Joining FETCH referencing the subscription
  /// (subscribe only).
  #[arg(long, default_value_t = false)]
  pub joining_fetch: bool,

  /// Joining FETCH start group (subscribe + --joining-fetch only)
  #[arg(long, default_value_t = 0)]
  pub joining_start: u64,

  /// Joining FETCH type (subscribe + --joining-fetch only)
  #[arg(long, value_enum, default_value = "relative")]
  pub joining_type: CliJoiningType,

  /// Edge only: the server-ranked dataset folder (catalog.json, tile_<k>_0_0/); every tile is read from it at start-up
  #[arg(long, default_value = "")]
  pub dataset: String,

  /// Edge only: Unix sockets of edge/scheduler.py processes on the same catalog (comma separated); subscriber sid
  /// is ranked by the socket at sid mod n, so several selectors share the subscribers; the first gives the tile offsets, which
  /// every other must match
  #[arg(long, value_delimiter = ',', default_value = "/tmp/vcuts_scheduler.sock")]
  pub selector_sockets: Vec<String>,

  /// Edge only: scheduler tick in ms (must match scheduler.py --tick)
  #[arg(long, default_value_t = 300)]
  pub tick_ms: u64,

  /// Edge only: parallel streams (subgroups) per tick
  #[arg(long, default_value_t = 4)]
  pub streams: usize,

  /// Edge only: Gaussians per batch (one MoQ object)
  #[arg(long, default_value_t = 1024)]
  pub batch: usize,

  /// Edge only: bytes per Gaussian row in the tile PLYs
  #[arg(long, default_value_t = 248)]
  pub row_bytes: usize,

  /// Edge only: how a batch is coded on the wire (config/gsmoqt.yaml transport.codec)
  #[arg(long, value_enum, default_value = "raw")]
  pub codec: CodecKind,

  /// Edge only, codec spz: bits of SH degree 1
  #[arg(long, default_value_t = 8)]
  pub sh1_bits: u8,

  /// Edge only, codec spz: bits of SH degrees 2-3
  #[arg(long, default_value_t = 8)]
  pub sh_rest_bits: u8,

  /// publish-namespace only: PUBLISH every track the dataset's catalog.json names at start (draft-18 §9.5, way 1), so the
  /// relay's cache holds the scene before a viewer asks; READY is written into --log-dir once the relay reports every
  /// track's last object. Without it every track is served on demand (a cold relay)
  #[arg(long, default_value_t = false)]
  pub publish_tracks: bool,

  /// Edge: directory for origin_fetch.csv and edge_ticks_<sid>.csv. publish-namespace --publish-tracks: where READY is written
  #[arg(long, default_value = "edge_logs")]
  pub log_dir: String,

  /// Edge only: read every tile from --dataset before accepting subscribers
  #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
  pub prefetch_all: bool,

  /// Edge only: the selector ranks at the viewport predictor's pose (libs/predictors: linear regression over the last
  /// 0.5 s of the viewer's poses) this many seconds after now (the tick; config
  /// server.tick_s) plus the server-relay round trip (QUIC of the edge's connection) plus the relay-viewer round trip (the relay's
  /// smoothed RTT on its rate/<sid> track), i.e. when the batch has arrived; 0 = the viewer's latest reported pose. Errors in
  /// <log-dir>/pose_error_<sid>.csv, the horizon used per tick in <log-dir>/predict_horizon_<sid>.csv.
  #[arg(long, default_value_t = 0.0)]
  pub predict_base_s: f64,

  /// Edge only: where the selector's per-tick bandwidth comes from. none = the selector's --known-mbps; client = the estimate in each pose object (client
  /// --bw-estimator); relay = the relay's QUIC rate toward the viewer, subscribed on `rate/<sid>`. With client or relay
  /// the requests are 112 B instead of 104 and the selector must run with --bw-in-request; until the first value arrives the
  /// request carries QUIC's initial rate (BBR's initial window over the initial RTT).
  #[arg(long, value_enum, default_value = "none")]
  pub bw_source: BwSource,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CodecKind {
  /// Rows as stored in the tile PLYs
  Raw,
  /// One SPZ blob per batch, positions included (the batch's u32 Gaussian indices stay uncoded)
  Spz,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum BwSource {
  None,
  Client,
  Relay,
}
