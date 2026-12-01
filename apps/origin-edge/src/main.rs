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
mod utils;
mod send_policy;
mod edge;
mod subscribe_load;

use clap::Parser;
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

  if let Command::SubscribeLoad = cli.command {
    return subscribe_load::run(subscribe_load::LoadConfig {
      server: cli.server,
      viewer_port_base: cli.viewer_port_base,
      namespace: cli.namespace,
      viewers: cli.viewers,
      tracks: cli.tracks,
      duration: std::time::Duration::from_secs(cli.duration),
      update_interval: std::time::Duration::from_millis(cli.interval),
    })
    .await;
  }

  let moq_conn =
    MoqConnection::establish(&cli.server, cli.no_cert_validation, cli.transport).await?;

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
        publish_tracks: cli.publish_tracks,
        log_dir: cli.log_dir,
        send_policy: cli.send_policy,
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
      };
      subscriber::run(moq_conn, config).await
    }
    Command::SubscribeTracks => {
      subscriber::run_subscribe_tracks(moq_conn, cli.namespace, cli.duration).await
    }
    Command::Edge => {
      // spz-sys encodes the 59-float row of the PLY (236 B); another row size would panic inside the encoder thread
      if cli.codec == cli::CodecKind::Spz && cli.row_bytes != 236 {
        anyhow::bail!("--codec spz needs --row-bytes 236, got {}", cli.row_bytes);
      }
      anyhow::ensure!(!cli.dataset.is_empty(), "-c edge needs --dataset (the server-ranked dataset folder)");
      let config = edge::EdgeConfig {
        dataset: cli.dataset,
        selector_sockets: cli.selector_sockets,
        tick_ms: cli.tick_ms,
        streams: cli.streams,
        batch: cli.batch,
        row_bytes: cli.row_bytes,
        codec: edge::Codec::new(cli.codec, cli.sh1_bits, cli.sh_rest_bits),
        log_dir: cli.log_dir,
        prefetch_all: cli.prefetch_all,
        predict_base_s: cli.predict_base_s,
        bw_source: cli.bw_source,
      };
      edge::run(moq_conn, config).await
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
    Command::SubscribeLoad => unreachable!("handled before the connection"),
  }
}
