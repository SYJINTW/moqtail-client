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
mod viewer;
mod buffer;
mod moqsplat_view;
mod tile_model;
mod estimates;
mod whole_tile;

use clap::Parser;
use cli::{Cli, Command};
use connection::MoqConnection;
use tracing::info;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::LevelFilter;

#[tokio::main]
async fn main() -> Result<(), anyhow::Error> {
  init_logging();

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
    Command::VcutsView => {
      let config = viewer::ViewConfig {
        sid: cli.sid,
        trace: std::env::var("MOQ_TRACE_PATH").expect("vcuts-view needs MOQ_TRACE_PATH"),
        fps: cli.fps,
        out_dir: cli.save_frame_dir,
        bw_estimator: cli.bw_estimator,
      };
      viewer::run(moq_conn, config).await
    }
    Command::MoqsplatView => {
      let config = moqsplat_view::MoqsplatConfig {
        catalog: cli.catalog,
        trace: std::env::var("MOQ_TRACE_PATH").ok(),
        fps: cli.fps,
        out_dir: cli.save_frame_dir,
        namespace: cli.namespace,
        guard: cli.guard,
        loop_ms: cli.loop_ms,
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
        bw_estimator: cli.bw_estimator,
        predict_horizon_s: cli.predict_horizon_s,
        buffer_mb: cli.buffer_mb,
        buffer_policy: cli.buffer_policy,
        buffer_horizon_s: cli.buffer_horizon_s,
        known_mbps: cli.known_mbps,
      };
      moqsplat_view::run(moq_conn, config).await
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

fn init_logging() {
  let env_filter = EnvFilter::builder()
    .with_default_directive(LevelFilter::INFO.into())
    .from_env_lossy();

  tracing_subscriber::fmt()
    .with_target(true)
    .with_level(true)
    .with_env_filter(env_filter)
    .init();
}
