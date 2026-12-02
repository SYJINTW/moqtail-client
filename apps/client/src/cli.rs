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
  /// Publish the pose from MOQ_TRACE_PATH, log the Gaussians the server sends (policy/server_ranked.rs)
  #[value(alias = "vcuts-view")]
  ServerRanked,
  /// Subscribe to catalog tracks and set their priorities; logs arrivals (policy/client_ranked.rs)
  #[value(alias = "moqsplat-view")]
  ClientRanked,
}

#[derive(Clone, Copy, Debug, PartialEq, ValueEnum)]
pub enum RequestPolicyKind {
  /// Tile order from the manifest
  Original,
  /// Visibility / distance / layer utility per byte (VCUTS tile-based baseline)
  #[value(name = "vd_lod")]
  VdLod,
}

#[derive(Clone, Copy, Debug, PartialEq, clap::ValueEnum)]
pub enum TileModelSource {
  /// Tile quality, priorities and orders from the --priorities file
  File,
  /// Tile quality model run on the client from its own pose every tick
  Online,
  /// Tile-based baseline ranking run on the client from its own pose every tick: tiles by LTS's score V/d² (in view 1, else 0; no per-byte term), nearest first
  VisibilityDistance,
}

#[derive(Clone, Copy, Debug, PartialEq, clap::ValueEnum)]
pub enum BwEstimator {
  /// No estimate: server and relay use the true cap
  Off,
  /// Harmonic mean of the last 0.5 s
  Harmonic,
  /// Exponentially weighted moving average, weight 0.2
  Ewma,
}

impl BwEstimator {
  pub fn kind(self) -> Option<predictors::bandwidth::Kind> {
    match self {
      Self::Off => None,
      Self::Harmonic => Some(predictors::bandwidth::Kind::Harmonic),
      Self::Ewma => Some(predictors::bandwidth::Kind::Ewma),
    }
  }
}

#[derive(Parser, Debug)]
#[command(
  name = "moqtail-client",
  author,
  version,
  about = "MOQtail test client"
)]
pub struct Cli {
    /// Command to run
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

    /// QUIC flow-control credit per stream in MB (receive window): how far the relay may send ahead of what this
    /// client has read on one track; large, so a track is never held back by it. 0 = quinn default (1.25 MB).
    #[arg(long, default_value_t = 1024)]
    pub stream_window_mb: u64,

    /// Delivery mode: how objects are sent/received (subgroup streams or QUIC datagrams)
    #[arg(long, value_enum, default_value = "subgroup")]
    pub delivery_mode: DeliveryMode,

    /// Number of groups to send (publish only)
    #[arg(long, default_value_t = 100)]
    pub group_count: u64,

    /// Interval between objects in milliseconds (publish only)
    #[arg(long, short, default_value_t = 1000)]
    pub interval: u64,

    /// Number of objects per group (publish only)
    #[arg(long, default_value_t = 10)]
    pub objects_per_group: u64,

    /// Stride between object IDs in a group; >1 leaves gaps and sets Prior Object ID Gap (publish only)
    #[arg(long, default_value_t = 1)]
    pub object_id_step: u64,

    /// Stride between group IDs; >1 leaves gaps and sets Prior Group ID Gap (publish only)
    #[arg(long, default_value_t = 1)]
    pub group_id_step: u64,

    /// Payload size in bytes (publish only)
    #[arg(long, default_value_t = 1200)]
    pub payload_size: usize,

    /// Track alias (publish only, random if not specified)
    #[arg(long)]
    pub track_alias: Option<u64>,

    /// Duration to listen in seconds, 0 = indefinite (subscribe only)
    #[arg(long, short, default_value_t = 0)]
    pub duration: u64,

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

    /// Group order for the track (subscribe only)
    #[arg(long, value_enum, default_value = "ascending")]
    pub group_order: CliGroupOrder,

    /// Extra track to subscribe to, as "track-name:priority", e.g. demo2:200
    #[arg(long)]
    pub extra_track: Option<String>,

    /// Subscription Forward State (subscribe only)
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub forward: bool,

    /// Seconds after subscribing to send a REQUEST_UPDATE setting Forward State 1 (subscribe only, 0 = never)
    #[arg(long, default_value_t = 0)]
    pub update_forward_after: u64,

    /// After subscribing, issue a Joining FETCH (subscribe only)
    #[arg(long, default_value_t = false)]
    pub joining_fetch: bool,

    /// Joining FETCH start group (subscribe + --joining-fetch only)
    #[arg(long, default_value_t = 0)]
    pub joining_start: u64,

    /// Joining FETCH type (subscribe + --joining-fetch only)
    #[arg(long, value_enum, default_value = "relative")]
    pub joining_type: CliJoiningType,

    /// Show frames in a window instead of saving them (subscribe only)
    #[arg(long)]
    pub window: bool,

    /// Folder for the saved frames and logs (subscribe only)
    #[arg(long, default_value = "./output")]
    pub save_frame_dir: String,

    /// Subscribe to every track and drain it, to fill the relay cache (subscribe only)
    #[arg(long, default_value = "false")]
    pub is_guard: bool,

    /// Fetch tracks instead of subscribing (subscribe only)
    #[arg(long, default_value = "false")]
    pub use_fetch: bool,

    /// Render/playback rate of the camera trace (subscribe only)
    #[arg(long, default_value_t = 15)]
    pub fps: u32,

    /// Render width in pixels (subscribe; client-ranked, server-ranked: the in-view tests' image: visibility-distance ranking, buffer, whole tiles)
    #[arg(long, default_value_t = 800)]
    pub width: u32,

    /// Render height in pixels (subscribe; client-ranked, server-ranked: the in-view tests' image, as --width)
    #[arg(long, default_value_t = 800)]
    pub height: u32,

    /// GPU preallocation in Gaussians, ~472 B each (subscribe only)
    #[arg(long, default_value_t = 50_000_000)]
    pub max_points: usize,

    /// Tile request policy (subscribe only)
    #[arg(long, value_enum, default_value = "original")]
    pub request_policy: RequestPolicyKind,

    /// server-ranked only: subscriber id (delivery track edge/<sid>, pose namespace pose/<sid>)
    #[arg(long, default_value_t = 0)]
    pub sid: u32,

    /// client-ranked: catalog.json of the dataset it streams; server-ranked: of the server dataset (data/<scene>_equal_count; its tile offsets are checked against every batch)
    #[arg(long, default_value = "")]
    pub catalog: String,

    /// client-ranked: priority loop period in ms (paper: 100); server-ranked: buffer tick
    #[arg(long, default_value_t = 100)]
    pub loop_ms: u64,

    /// client-ranked only: distance weight W_d of the priority (MoQSplat Eq. 1)
    #[arg(long, default_value_t = 0.5)]
    pub w_d: f64,
    /// client-ranked only: angle weight W_a (Eq. 1)
    #[arg(long, default_value_t = 0.5)]
    pub w_a: f64,
    /// client-ranked only: maximum viewing distance D_max (Eq. 1)
    #[arg(long, default_value_t = 50.0)]
    pub d_max: f64,

    /// client-ranked only: JSON of per-frame tile priorities and orders, instead of Eq. 1
    #[arg(long, default_value = "")]
    pub priorities: String,

    /// client-ranked with --priorities or --tile-model online: how tiles are requested
    #[arg(long, value_enum, default_value = "rank")]
    pub delivery: gsmoq_rank::delivery::Delivery,

    /// client-ranked, --delivery window: tiles in flight (VCUTS T)
    #[arg(long, default_value_t = 4)]
    pub tiles_in_flight: usize,

    /// client-ranked: most tracks subscribed and not complete at once (0 = no limit)
    #[arg(long, default_value_t = 0)]
    pub max_subscribed: usize,

    /// client-ranked: tracks allowed in the first tick when ramping up
    #[arg(long, default_value_t = 10)]
    pub ramp_start: usize,
    /// client-ranked: tracks added to the limit every tick (0 = no ramp)
    #[arg(long, default_value_t = 0)]
    pub ramp_step: usize,

    /// client-ranked: source of tile quality, priorities and orders
    #[arg(long, value_enum, default_value = "file")]
    pub tile_model: TileModelSource,

    /// client-ranked, server-ranked: client bandwidth estimate from bytes received, sent to the relay and logged to bw_estimate.csv
    #[arg(long, value_enum, default_value = "off")]
    pub bw_estimator: BwEstimator,

    /// client-ranked: rank tiles at the predicted pose this many seconds ahead plus the connection's smoothed RTT (measured every
    /// tick; the time the requested data needs to arrive); 0 = the true pose, no RTT (not with --priorities). Logs predict_horizon.csv
    #[arg(long, default_value_t = 0.0)]
    pub predict_base_s: f64,

    /// client-ranked, server-ranked: client buffer limit in MB of decoded Gaussians (236 B each; 1000 = 4.2 M); 0 = no limit
    #[arg(long, default_value_t = 0.0)]
    pub buffer_mb: f64,

    /// client-ranked, server-ranked with --buffer-mb: seconds ahead the visibility and quality policies look
    #[arg(long, default_value_t = 1.0)]
    pub buffer_horizon_s: f64,

    /// client-ranked, server-ranked with --buffer-policy quality | visibility-quality: how a track is scored (buffer.rs `QualityScore`):
    /// q̂ of its tile as the max or the mean over the current and four predicted poses, `_held`: times the share of the track's
    /// energy the client holds. `_held` needs a client-ranked dataset (catalog `object_weight`)
    #[arg(long, value_enum, default_value = "max")]
    pub buffer_quality_score: crate::buffer::QualityScore,

    /// client-ranked, server-ranked with --buffer-policy quality | visibility-quality: the buffer's score is the max or mean over the
    /// current and four predicted poses of q̂. true: a pose where the tile is out of view contributes 0; false: every pose
    /// contributes the model's prediction for every tile with weight > 0. The request priorities keep the view test; a
    /// client-ranked viewer whose buffer is full admits a new track by this score too. With visibility-quality a tile out of
    /// view at all five poses is still ranked by distance
    #[arg(long, action = clap::ArgAction::Set, default_value_t = true)]
    pub buffer_quality_view_test: bool,

    /// client-ranked, server-ranked: the box of every tile-in-view test (ranking, tile quality model, buffer, whole-tile
    /// requests): the tiling cell, or the union of the tile's primitives' extents (config visibility.box)
    #[arg(long, value_enum, default_value = "cell")]
    pub visibility_box: gsmoq_rank::tile_model::VisBox,

    /// client-ranked, server-ranked with --buffer-mb: the buffer's four future poses are the camera path's own frames (perfect
    /// prediction); the request loop's ranking keeps its pose source (--predict-base-s)
    #[arg(long)]
    pub buffer_true_future_poses: bool,

    /// client-ranked, server-ranked with --buffer-mb: which track (server-ranked: which tile) is evicted first when full (buffer.rs)
    #[arg(long, value_enum, default_value = "lru")]
    pub buffer_policy: crate::buffer::Policy,

    /// client-ranked with --buffer-mb: what one eviction removes: a whole track, or one MoQ object, the last one a track holds
    /// (--buffer-policy quality or visibility-quality with a held --buffer-quality-score; not with --delivery whole)
    #[arg(long, value_enum, default_value = "track")]
    pub buffer_unit: crate::buffer::Unit,

    /// client-ranked, server-ranked with --buffer-policy quality: folder with catalog.json and tile_model_online.json of the tile quality model
    /// (data/export_tile_model.py); default the --catalog's folder (client-ranked). server-ranked: required, with the same tiles as --catalog
    #[arg(long)]
    pub tile_quality_dir: Option<String>,

    /// client-ranked, server-ranked with --buffer-policy quality: which exported tile quality model the client reads. Not given: the scene's own
    /// (tile_model_online.json, with --visibility-box extent tile_model_online_extent.json); NAME: the candidate model exported
    /// as tile_model_online[_extent]_NAME.json (GS-MOQT data/export_tile_model.py --variant NAME; config ml_tile_model.variant)
    #[arg(long)]
    pub tile_model_variant: Option<String>,
}
