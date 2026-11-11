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
  /// VCUTS viewer: publish pose from MOQ_TRACE_PATH, log Gaussians from the edge (see viewer.rs)
  VcutsView,
  /// MoQSplat baseline subscriber: ΔP priorities per Group, log objects (see moqsplat_view.rs)
  MoqsplatView,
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

    /// Interval between objects in milliseconds (publish only)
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

    // [YC] add: window player
    #[arg(long, help = "啟動即時視窗播放模式 (Window Player)")]
    pub window: bool,

    /// [YC] add: 設定輸出圖片的資料夾路徑
    #[arg(long, default_value = "./output")]
    pub save_frame_dir: String,

    /// [YC] add: 設定是否為守護者模式
    #[arg(long, default_value = "false")]
    pub is_guard: bool,

    /// [YC] add: 設定是否使用 FETCH
    #[arg(long, default_value = "false")]
    pub use_fetch: bool,

    /// Render/playback rate of the camera trace (subscribe only)
    #[arg(long, default_value_t = 15)]
    pub fps: u32,

    /// Render width in pixels (subscribe only)
    #[arg(long, default_value_t = 800)]
    pub width: u32,

    /// Render height in pixels (subscribe only)
    #[arg(long, default_value_t = 800)]
    pub height: u32,

    /// GPU preallocation in Gaussians (subscribe only). ~472 B each (AoS + SoA copies): 50M ≈ 22 GiB.
    #[arg(long, default_value_t = 50_000_000)]
    pub max_points: usize,

    /// Request policy (subscribe only): what to ask for, in which order, at which priority: `original` = the testbed's unchanged logic: at startup every base layer in manifest order, all equally urgent; then visible > base layer > near; `vd_lod` = Tile-Based baseline from the VCUTS paper (visibility/distance utility per byte, not VCUTS itself), cold start ordered from the first trace pose. See request_policy.rs.
    #[arg(long, default_value = "original")]
    pub request_policy: String,

    /// vcuts-view only: subscriber id (delivery track edge/<sid>, pose namespace pose/<sid>)
    #[arg(long, default_value_t = 0)]
    pub sid: u32,

    /// moqsplat-view only: catalog.json of the MoQSplat dataset (data/<scene>_moqsplat)
    #[arg(long, default_value = "")]
    pub catalog: String,

    /// moqsplat-view only: subscribe every track once and hold (fills the relay cache); no trace needed
    #[arg(long, default_value_t = false)]
    pub guard: bool,

    /// moqsplat-view only: priority loop period in ms (paper: 100)
    #[arg(long, default_value_t = 100)]
    pub loop_ms: u64,

    /// moqsplat-view only: ΔP distance weight W_d, angle weight W_a, maximum viewing distance D_max (paper Eq. 1)
    #[arg(long, default_value_t = 0.5)]
    pub w_d: f64,
    #[arg(long, default_value_t = 0.5)]
    pub w_a: f64,
    #[arg(long, default_value_t = 50.0)]
    pub d_max: f64,

    /// moqsplat-view only: per-frame tile priorities and orders (JSON {"prio": [[u8; tiles]; frames], "dir": [[layer; tiles]; frames]})
    /// instead of Eq. 1: each tile (catalog Group) gets one track, the layer `dir` names when it is first subscribed
    #[arg(long, default_value = "")]
    pub priorities: String,

    /// moqsplat-view with --priorities: how tiles are requested (user 2026-11-02; MoQ priority 0 = most urgent).
    /// `rank` = every tile subscribed at once, priority = rank of q̂_k (stage 1 sweep 2026-10-31).
    /// `share` = every tile subscribed, priority = rank of q̂_k x (weight of the tile's next object / tile weight).
    /// `weight` = every tile subscribed, priority = rank of the weight of the tile's next object (no tile model).
    /// `window` = VCUTS Algorithm 2: --tiles-in-flight tiles at equal priority, each sent to the end; a freed slot
    /// takes the unrequested tile with the highest q̂_k / tile bytes.
    /// `whole` = LTS-like: whole tiles in view, by rank, as many as one 500 ms window's budget (--known-mbps) holds;
    /// a tile counts only when complete (whole_tile.rs).
    #[arg(long, default_value = "rank")]
    pub delivery: String,

    /// moqsplat-view, --delivery window: tiles in flight (VCUTS T)
    #[arg(long, default_value_t = 4)]
    pub tiles_in_flight: usize,

    /// moqsplat-view: most tracks subscribed and not yet complete at once (0 = no limit: every track in the first tick).
    /// A complete track frees a slot; the next tracks go out in priority order.
    #[arg(long, default_value_t = 0)]
    pub max_subscribed: usize,

    /// moqsplat-view: ramp-up of the limit: start with --ramp-start tracks, add --ramp-step more every tick (0 = no ramp).
    #[arg(long, default_value_t = 10)]
    pub ramp_start: usize,
    #[arg(long, default_value_t = 0)]
    pub ramp_step: usize,

    /// moqsplat-view: where q̂_k, tile priorities and orders come from. `file` = --priorities (precomputed offline);
    /// `online` = the tile quality model on the client, from its own pose every tick (`<catalog dir>/tile_model_online.json`
    /// from GS-MOQT data/export_tile_model.py; --priorities is then ignored), logged to `<save-frame-dir>/q_hat.csv`
    #[arg(long, default_value = "file")]
    pub tile_model: String,

    /// moqsplat-view: client buffer limit in MB of decoded Gaussians (catalog row_bytes, 236 B, each; 1000 = 4.2 M).
    /// 0 = no limit (default). Needs tile boxes in the catalog. Logs `<save-frame-dir>/{buffer,evictions}.csv`.
    #[arg(long, default_value_t = 0.0)]
    pub buffer_mb: f64,

    /// moqsplat-view with --buffer-mb: which track goes first when full (buffer.rs): `lru` (tile out of view longest),
    /// `lfu` (tile in view in fewest ticks), `predictive` (not in view now or within 1 s of the extrapolated path)
    #[arg(long, default_value = "lru")]
    pub buffer_policy: String,

    /// moqsplat-view --delivery whole: link rate in Mbit/s the whole-tile request budget assumes (the true cap)
    #[arg(long, default_value_t = 0.0)]
    pub known_mbps: f64,
}
