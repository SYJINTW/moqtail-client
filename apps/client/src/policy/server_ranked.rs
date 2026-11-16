//! Server-ranked delivery (`-c vcuts-view`: peer-to-peer, tile-based, VCUTS): the server decides which Gaussians go in
//! which order; this client reports what the server lacks and receives what it sends. The pose reporter.
//!
//! - publishes namespace `pose/<sid>`; on the relay's SUBSCRIBE for track `pose` it sends one object per trace frame
//!   at `--fps`: t f64, frame u32, c2w 16 x f32 (trace row order), fov_x f32, bytes_rx u64, client bandwidth estimate
//!   f64 bytes/s (0 = none) (96 B), then the buffer report: full u32 (1 = buffer at 95 % of its limit), n u32, n x u32
//!   tiles evicted since the previous pose object (`encode_pose`; always present, n = 0 without a buffer)
//! - subscribes `edge`/`<sid>`; every object is a batch: pose_frame u32 (newest pose object the server had read when it
//!   planned the batch), count u32, tiling hash u32 (checked against `--catalog`), count x u32 flat positions, count x rows
//! - with `--buffer-mb` (`--catalog` = the server dataset's catalog): a tile is the buffer's unit; the pose objects carry the
//!   core's `BufferReport`; the core drops rows of a tile in batches planned before the server read its eviction
//! - tells the core its one SUBSCRIBE for `subscribes.csv` (t_s negative = before the arrivals clock starts)

use crate::client_core::{BufferReport, Ctx, Decoder, DeliveryPolicy, Flow};
use crate::arrivals::Units;
use crate::nerf_trace::NeRfDatasetJson;
use crate::tile_model::TileModel;
use predictors::viewport::C2w;
use anyhow::Result;
use bytes::Bytes;
use moqtail::model::common::tuple::{Tuple, TupleField};
use moqtail::model::control::constant::GroupOrder;
use moqtail::model::control::control_message::ControlMessage;
use moqtail::model::control::publish_namespace::PublishNamespace;
use moqtail::model::control::subscribe::Subscribe;
use moqtail::model::control::subscribe_ok::SubscribeOk;
use moqtail::model::data::object::Object;
use moqtail::model::data::subgroup_header::SubgroupHeader;
use moqtail::model::data::subgroup_object::SubgroupObject;
use moqtail::model::parameter::message_parameter::MessageParameter;
use moqtail::transport::connection::TransportConnection;
use moqtail::transport::control_stream_handler::ControlStreamHandler;
use moqtail::transport::data_stream_handler::{HeaderInfo, SendDataStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::oneshot;
use tracing::{info, warn};

/// One pose object (see the module doc).
#[allow(clippy::too_many_arguments)]
fn encode_pose(t: f64, frame: u32, c2w: &[[f32; 4]; 4], fov_x: f32, bytes_rx: u64, bw_est: f64, full: bool, evicted: &[u32]) -> Vec<u8> {
  let mut p = Vec::with_capacity(104 + 4 * evicted.len());
  p.extend_from_slice(&t.to_le_bytes());
  p.extend_from_slice(&frame.to_le_bytes());
  for row in c2w {
    for v in row {
      p.extend_from_slice(&v.to_le_bytes());
    }
  }
  p.extend_from_slice(&fov_x.to_le_bytes());
  p.extend_from_slice(&bytes_rx.to_le_bytes());
  p.extend_from_slice(&bw_est.to_le_bytes());
  p.extend_from_slice(&(full as u32).to_le_bytes());
  p.extend_from_slice(&(evicted.len() as u32).to_le_bytes());
  for k in evicted {
    p.extend_from_slice(&k.to_le_bytes());
  }
  p
}

struct BatchDecoder {
  /// flat position of each tile's first Gaussian, then the total; empty without a buffer
  offsets: Arc<Vec<u64>>,
  /// `predictors::tiling_hash` of the `--catalog` dataset's tile offsets (None without one)
  tiling: Option<u32>,
}

impl Decoder for BatchDecoder {
  fn batches(&self) -> bool {
    true
  }

  fn decode(&self, obj: &Object) -> Option<Units> {
    let p = obj.payload.as_ref()?;
    let h = predictors::BATCH_HEADER_BYTES;
    if p.len() < h {
      return None;
    }
    let word = |i: usize| u32::from_le_bytes(p[4 * i..4 * i + 4].try_into().unwrap());
    let (pose_frame, n, server_tiling) = (word(0), word(1) as usize, word(2));
    if p.len() < h + 4 * n {
      warn!("[view] short batch: {} bytes for {} Gaussians", p.len(), n);
      return None;
    }
    if self.tiling.is_some_and(|t| t != server_tiling) {
      // the buffer would map positions to the wrong tiles (or panic under its lock): stop here with the cause
      // eprintln: exit skips the log writer's flush
      eprintln!("server's tiling hash {server_tiling:08x}, the --catalog's {:08x}: client and server read different datasets", self.tiling.unwrap());
      std::process::exit(2);
    }
    let positions: Vec<u32> = p[h..h + 4 * n].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let tiles = if self.offsets.is_empty() {
      vec![]
    } else {
      positions.iter().map(|&q| self.offsets.partition_point(|&o| o <= q as u64) - 1).collect()
    };
    Some(Units::Batch {
      pose_frame,
      positions,
      tiles,
      group: obj.location.group,
      subgroup: obj.subgroup_id.unwrap_or(0),
      object: obj.location.object,
      bytes: p.len() as u64,
    })
  }
}

pub struct ServerRanked {
  sid: u32,
  offsets: Arc<Vec<u64>>,
  /// `predictors::tiling_hash` of the `--catalog` dataset: every batch's must equal it
  tiling: Option<u32>,
  /// tile quality model for `--buffer-policy quality`
  quality: Option<TileModel>,
  t_subscribe: Instant,
  pose_alias: Option<oneshot::Receiver<u64>>,
  pose_task: Option<tokio::task::JoinHandle<Result<()>>>,
  /// the delivery SUBSCRIBE's request stream stays open for the session
  _delivery_request: ControlStreamHandler,
}

impl ServerRanked {
  /// Publishes `pose/<sid>`, subscribes `edge/<sid>`; the pose objects start with `start`. `offsets`: the tile offsets of
  /// the core's catalog read (`Prepared::tile_offsets`, empty without a buffer); `quality`: the tile quality model.
  pub async fn connect(conn: &Arc<TransportConnection>, sid: u32, offsets: Arc<Vec<u64>>, tiling: Option<u32>, quality: Option<TileModel>) -> Result<Self> {
    let ns = PublishNamespace::new(0, Tuple::from_utf8_path(&format!("pose/{sid}")), &[]);
    let (send, recv) = conn.open_bi().await?;
    let mut ns_stream = ControlStreamHandler::new(send, recv);
    ns_stream.send(&ControlMessage::PublishNamespace(Box::new(ns))).await.map_err(|e| anyhow::anyhow!("{:?}", e))?;
    match ns_stream.next_message().await {
      Ok(ControlMessage::RequestOk(_)) => {}
      other => anyhow::bail!("PUBLISH_NAMESPACE pose/{}: {:?}", sid, other),
    }
    let (alias_tx, alias_rx) = oneshot::channel::<u64>();
    let c = conn.clone();
    tokio::spawn(async move {
      let mut alias_tx = Some(alias_tx);
      let mut kept = Vec::new(); // request streams stay open while the edge holds the subscription
      while let Ok((send, recv)) = c.accept_bi().await {
        let mut rs = ControlStreamHandler::new(send, recv);
        if let Ok(ControlMessage::Subscribe(m)) = rs.next_message().await {
          let alias = 1;
          if rs.send_impl(&SubscribeOk::new(alias, vec![], vec![])).await.is_ok() {
            info!("[view] pose subscribed (request_id={})", m.request_id);
            if let Some(tx) = alias_tx.take() {
              let _ = tx.send(alias);
            }
          }
        }
        kept.push(rs);
      }
    });

    let sub = Subscribe::new_latest_object(
      1,
      Tuple::from_utf8_path("edge"),
      TupleField::from_utf8(&sid.to_string()),
      vec![
        MessageParameter::new_subscriber_priority(128),
        MessageParameter::new_group_order(GroupOrder::Ascending),
        MessageParameter::new_forward(true),
      ],
    );
    let (send, recv) = conn.open_bi().await?;
    let mut delivery_request = ControlStreamHandler::new(send, recv);
    let t_subscribe = Instant::now();
    delivery_request.send(&ControlMessage::Subscribe(Box::new(sub))).await.map_err(|e| anyhow::anyhow!("{:?}", e))?;
    match delivery_request.next_message().await {
      Ok(ControlMessage::SubscribeOk(m)) => info!("[view] edge/{} subscribed (track_alias={})", sid, m.track_alias),
      other => anyhow::bail!("SUBSCRIBE edge/{}: {:?}", sid, other),
    }
    Ok(Self { sid, offsets, tiling, quality, t_subscribe, pose_alias: Some(alias_rx), pose_task: None, _delivery_request: delivery_request })
  }
}

/// One pose object per trace frame at `fps`, on one long-lived stream.
async fn send_poses(
  conn: Arc<TransportConnection>, alias: u64, trace: Arc<NeRfDatasetJson>, fps: u32, received: Arc<AtomicU64>,
  bw_estimate: Option<Arc<AtomicU64>>, report: BufferReport,
) -> Result<()> {
  let stream = conn.open_uni().await?;
  let header = SubgroupHeader::new_with_explicit_id(alias, 0, 0, Some(128), true, false, true);
  let mut h = SendDataStream::new(Arc::new(tokio::sync::Mutex::new(stream)), HeaderInfo::Subgroup { header }).await?;
  let mut tick = tokio::time::interval(Duration::from_secs_f64(1.0 / fps as f64));
  for (i, f) in trace.frames.iter().enumerate() {
    tick.tick().await;
    let (full, evicted) = report.take(i as u32);
    let bw = bw_estimate.as_ref().map_or(0.0, |e| f64::from_bits(e.load(Ordering::Relaxed)));
    let p = encode_pose(i as f64 / fps as f64, i as u32, &f.transform_matrix, trace.camera_angle_x, received.load(Ordering::Relaxed), bw, full, &evicted);
    let obj = SubgroupObject { object_id: i as u64, properties: Some(vec![]), object_status: None, payload: Some(Bytes::from(p)) };
    h.send_object(&Object::try_from_subgroup(obj, alias, 0, Some(0), Some(128))?, None).await?;
    h.flush().await?;
  }
  Ok(())
}

impl DeliveryPolicy for ServerRanked {
  fn decoder(&self) -> Arc<dyn Decoder> {
    Arc::new(BatchDecoder { offsets: self.offsets.clone(), tiling: self.tiling })
  }

  async fn start(&mut self, ctx: &Ctx) -> Result<()> {
    // SUBSCRIBE send time on the arrivals.csv clock (negative: before t0)
    ctx.subscribes.record(-ctx.t0.duration_since(self.t_subscribe).as_secs_f64(), 1, 0, &format!("edge/{}", self.sid));
    let alias = tokio::time::timeout(Duration::from_secs(10), self.pose_alias.take().unwrap()).await??;
    let trace = ctx.trace.clone().ok_or_else(|| anyhow::anyhow!("vcuts-view needs MOQ_TRACE_PATH"))?;
    self.pose_task = Some(tokio::spawn(send_poses(ctx.conn.clone(), alias, trace, ctx.fps, ctx.received.clone(), ctx.bw_estimate.clone(), ctx.report.clone())));
    Ok(())
  }

  fn evictable(&self) -> Vec<bool> {
    vec![true; self.offsets.len().saturating_sub(1)]
  }

  fn tile_quality(&self, poses: &[C2w]) -> Option<Vec<f64>> {
    Some(self.quality.as_ref()?.max_quality(poses))
  }

  fn evicted(&mut self, _tiles: &[usize]) {}

  async fn tick(&mut self, _ctx: &mut Ctx) -> Result<Flow> {
    match &self.pose_task {
      Some(t) if t.is_finished() => {
        self.pose_task.take().unwrap().await??;
        Ok(Flow::Done)
      }
      _ => Ok(Flow::Continue),
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn batch_decoder_makes_batches() {
    use moqtail::model::common::location::Location;
    let offsets = vec![0, 10, 20];
    let d = BatchDecoder { offsets: Arc::new(offsets.clone()), tiling: Some(predictors::tiling_hash(&offsets)) };
    assert!(d.batches());
    let mut payload = vec![];
    for v in [3u32, 2, predictors::tiling_hash(&offsets), 4, 15] {
      payload.extend_from_slice(&v.to_le_bytes());
    }
    let mut obj = Object::try_from_subgroup(
      SubgroupObject { object_id: 0, properties: Some(vec![]), object_status: None, payload: Some(Bytes::from(payload)) },
      1,
      0,
      Some(0),
      Some(128),
    )
    .unwrap();
    obj.location = Location::new(0, 0);
    let Some(Units::Batch { pose_frame, positions, tiles, .. }) = d.decode(&obj) else { panic!("not a batch") };
    assert_eq!((pose_frame, positions, tiles), (3, vec![4, 15], vec![0, 1]));
  }

  #[test]
  fn pose_object_layout() {
    let c2w = [[1.0, 0.0, 0.0, 2.0], [0.0, 1.0, 0.0, 3.0], [0.0, 0.0, 1.0, 4.0], [0.0, 0.0, 0.0, 1.0]];
    let p = encode_pose(1.5, 22, &c2w, 0.9, 777, 1e6, true, &[4, 9]);
    assert_eq!(p.len(), 96 + 8 + 8);
    assert_eq!(u32::from_le_bytes(p[8..12].try_into().unwrap()), 22);
    assert_eq!(f32::from_le_bytes(p[12 + 4 * 3..12 + 4 * 4].try_into().unwrap()), 2.0); // row 0, translation x
    assert_eq!(u64::from_le_bytes(p[80..88].try_into().unwrap()), 777);
    assert_eq!(f64::from_le_bytes(p[88..96].try_into().unwrap()), 1e6);
    let tail: Vec<u32> = p[96..].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(tail, vec![1, 2, 4, 9]);
  }
}
