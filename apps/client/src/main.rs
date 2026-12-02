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

mod cli;
mod connection;
mod fetcher;
mod publisher;
mod stats;
mod subscriber;
mod scene_model;
mod utils;
mod scheduler;
mod models;
mod mesh_renderer;
mod decoders;
mod renderers;
mod camera_math;
mod nerf_trace;
mod viewport_predictor;
mod network_predictor;
mod visibility;
mod request_policy;
mod buffer;
mod arrivals;
mod client_core;
mod policy;
mod estimates;

use clap::Parser;
use gsmoq_rank::{tile_model, whole_tile};
use cli::{Cli, Command};
use connection::MoqConnection;
use tracing::info;

#[tokio::main]
async fn main() -> Result<(), anyhow::Error> {
  let _log = moqtail::log::init_logging();

  let cli = Cli::parse();

  info!(
    "Starting moqtail client: server={}, namespace={}, track={}",
    cli.server, cli.namespace, cli.track_name
  );

  let moq_conn =
    MoqConnection::establish(&cli.server, cli.no_cert_validation, cli.transport, cli.stream_window_mb).await?;

  match cli.command {
    Command::Publish => {
      let config = publisher::PublishConfig {
        namespace: cli.namespace,
        track_name: cli.track_name,
        delivery_mode: cli.delivery_mode,
        group_count: cli.group_count,
        interval: cli.interval,
        objects_per_group: cli.objects_per_group,
        object_id_step: cli.object_id_step,
        group_id_step: cli.group_id_step,
        payload_size: cli.payload_size,
        track_alias: cli
          .track_alias
          .unwrap_or_else(|| rand::random::<u64>() & ((1u64 << 62) - 1)),
        publisher_priority: cli.publisher_priority,
      };
      publisher::run(moq_conn, config).await
    }
    Command::PublishNamespace => {
      let config = publisher::PublishNamespaceConfig {
        namespace: cli.namespace,
        delivery_mode: cli.delivery_mode,
        group_count: cli.group_count,
        interval: cli.interval,
        objects_per_group: cli.objects_per_group,
        object_id_step: cli.object_id_step,
        group_id_step: cli.group_id_step,
        payload_size: cli.payload_size,
        publisher_priority: cli.publisher_priority,
      };
      publisher::run_namespace(moq_conn, config).await
    }
    Command::Subscribe => {
      let config = subscriber::SubscribeConfig {
        namespace: cli.namespace,
        track_name: cli.track_name,
        delivery_mode: cli.delivery_mode,
        duration: cli.duration,
        subscriber_priority: cli.subscriber_priority,
        group_order: cli.group_order.into(),
        extra_track: cli.extra_track.as_deref().and_then(|s| {
          let (name, prio) = s.rsplit_once(':')?;
          let priority: u8 = prio.parse().ok()?;
          Some((name.to_string(), priority))
        }),
        forward: cli.forward,
        joining_fetch: cli.joining_fetch,
        joining_start: cli.joining_start,
        joining_type: cli.joining_type.into(),
        update_forward_after: cli.update_forward_after,
        window: cli.window,
        output_dir: cli.save_frame_dir,
        is_guard: cli.is_guard,
        use_fetch: cli.use_fetch,
        fps: cli.fps,
        width: cli.width,
        height: cli.height,
        max_points: cli.max_points,
        request_policy: cli.request_policy,
      };
      subscriber::run(moq_conn, config).await
    }
    Command::SubscribeTracks => {
      subscriber::run_subscribe_tracks(moq_conn, cli.namespace, cli.duration).await
    }
    Command::ServerRanked => {
      anyhow::ensure!(
        cli.predict_base_s == 0.0,
        "server-ranked has no --predict-base-s: the server predicts (origin-edge --predict-base-s)"
      );
      let prepared = client_core::prepare(client_core::CoreConfig::from_cli(&cli))?;
      anyhow::ensure!(prepared.cfg().trace.is_some(), "server-ranked needs MOQ_TRACE_PATH");
      anyhow::ensure!(cli.buffer_unit == buffer::Unit::Track, "--buffer-unit object is client-ranked only: a server-ranked viewer holds batches, not a track's objects");
      let mut quality = None;
      if let Some(b) = prepared.buffer() {
        anyhow::ensure!(b.lock().unwrap().n_layers() == 1, "server-ranked buffer: one layer per tile");
        if prepared.cfg().buffer_policy.uses_quality() {
          let dir = cli.tile_quality_dir.as_deref().ok_or_else(|| anyhow::anyhow!("server-ranked --buffer-policy {:?} needs --tile-quality-dir", prepared.cfg().buffer_policy))?;
          let (spec, catalog) = policy::client_ranked::tile_quality_files(Some(dir), &cli.catalog, cli.visibility_box, cli.tile_model_variant.as_deref());
          let catalog = client_core::read_json(&catalog)?;
          let trace = prepared.cfg().trace.as_deref().expect("checked above");
          let model = tile_model::TileModel::load(&spec, &catalog, trace, prepared.cfg().visibility_box)?;
          let tiles = prepared.tile_offsets().len() - 1;
          anyhow::ensure!(model.n_tiles() == tiles, "--tile-quality-dir has {} tiles, --catalog {tiles}", model.n_tiles());
          policy::client_ranked::ensure_same_tile_boxes(prepared.catalog()?, &catalog, cli.visibility_box)?;
          quality = Some(model);
        }
      }
      let offsets: Vec<u64> = serde_json::from_value(prepared.catalog()?["index_offsets"].clone())?;
      let tiling = Some(predictors::tiling_hash(&offsets));
      let policy = policy::server_ranked::ServerRanked::connect(&moq_conn.connection, cli.sid, prepared.tile_offsets(), tiling, quality).await?;
      client_core::run(moq_conn, prepared, policy).await
    }
    Command::ClientRanked => {
      anyhow::ensure!(cli.buffer_unit == buffer::Unit::Track || cli.delivery != gsmoq_rank::delivery::Delivery::Whole, "--buffer-unit object: not with --delivery whole (whole tiles)");
      let core = client_core::CoreConfig::from_cli(&cli);
      let config = policy::client_ranked::ClientRankedConfig {
        catalog: cli.catalog,
        namespace: cli.namespace,
        w_d: cli.w_d,
        w_a: cli.w_a,
        d_max: cli.d_max,
        priorities: cli.priorities,
        delivery: cli.delivery,
        window: cli.tiles_in_flight,
        max_subscribed: cli.max_subscribed,
        ramp_start: cli.ramp_start,
        ramp_step: cli.ramp_step,
        tile_model: cli.tile_model,
        buffer_policy: core.buffer_policy,
        tile_quality_dir: cli.tile_quality_dir,
        width: cli.width,
        height: cli.height,
        trace: core.trace.clone(),
        visibility_box: cli.visibility_box,
        tile_model_variant: cli.tile_model_variant,
      };
      let prepared = client_core::prepare(core)?;
      let policy = policy::client_ranked::ClientRanked::new(config, prepared.catalog()?, &prepared.cfg().out_dir)?;
      client_core::run(moq_conn, prepared, policy).await
    }
    Command::Fetch => {
      let config = fetcher::FetchConfig {
        namespace: cli.namespace,
        track_name: cli.track_name,
        start_group: cli.start_group,
        start_object: cli.start_object,
        end_group: cli.end_group,
        end_object: cli.end_object,
        cancel_after: cli.cancel_after,
      };
      fetcher::run(moq_conn, config).await
    }
  }
}
