//! Pose reporter (`-c vcuts-view`): one subscriber of the server's edge sender. No rendering: it publishes its pose
//! from a trace and logs which Gaussians arrived when.
//!
//! - publishes namespace `pose/<sid>`; on the relay's SUBSCRIBE for track `pose` it sends one object per trace frame
//!   at `--fps`: t f64, frame u32, c2w 16 x f32 (trace row order), fov_x f32, bytes_rx u64, client bandwidth estimate
//!   f64 bytes/s (0 = none) (96 B)
//! - subscribes `edge`/`<sid>`; every object is a batch: count u32, count x u32 flat positions, count x rows
//! - writes `<out>/arrivals.bin` (per batch: t_us u64, count u32, count x u32) and `<out>/arrivals.csv`

use crate::connection::MoqConnection;
use crate::nerf_trace::NeRfDatasetJson;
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
use moqtail::transport::control_stream_handler::ControlStreamHandler;
use moqtail::transport::data_stream_handler::{HeaderInfo, RecvDataStream, SendDataStream};
use std::collections::BTreeMap;
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::{Mutex, RwLock, oneshot};
use tracing::{info, warn};

pub struct ViewConfig {
  pub sid: u32,
  pub trace: String,
  pub fps: u32,
  pub out_dir: String,
  pub bw_estimator: crate::cli::BwEstimator,
}

pub async fn run(moq: MoqConnection, cfg: ViewConfig) -> Result<()> {
  std::fs::create_dir_all(&cfg.out_dir)?;
  let bw_kind = cfg.bw_estimator.kind();
  let trace: NeRfDatasetJson = serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(&cfg.trace)?))?;
  let conn = moq.connection.clone();

  // 1. pose namespace, and answer the relay's SUBSCRIBE for it
  let ns = PublishNamespace::new(0, Tuple::from_utf8_path(&format!("pose/{}", cfg.sid)), &[]);
  let (send, recv) = conn.open_bi().await?;
  let mut ns_stream = ControlStreamHandler::new(send, recv);
  ns_stream.send(&ControlMessage::PublishNamespace(Box::new(ns))).await.map_err(|e| anyhow::anyhow!("{:?}", e))?;
  match ns_stream.next_message().await {
    Ok(ControlMessage::RequestOk(_)) => {}
    other => anyhow::bail!("PUBLISH_NAMESPACE pose/{}: {:?}", cfg.sid, other),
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

  // 2. delivery track
  let sub = Subscribe::new_latest_object(
    1,
    Tuple::from_utf8_path("edge"),
    TupleField::from_utf8(&cfg.sid.to_string()),
    vec![
      MessageParameter::new_subscriber_priority(128),
      MessageParameter::new_group_order(GroupOrder::Ascending),
      MessageParameter::new_forward(true),
    ],
  );
  let (send, recv) = conn.open_bi().await?;
  let mut deliver_rs = ControlStreamHandler::new(send, recv);
  let t_sub = Instant::now();
  deliver_rs.send(&ControlMessage::Subscribe(Box::new(sub))).await.map_err(|e| anyhow::anyhow!("{:?}", e))?;
  match deliver_rs.next_message().await {
    Ok(ControlMessage::SubscribeOk(m)) => info!("[view] edge/{} subscribed (track_alias={})", cfg.sid, m.track_alias),
    other => anyhow::bail!("SUBSCRIBE edge/{}: {:?}", cfg.sid, other),
  }

  // 3. receive batches
  let t0 = Instant::now();
  // SUBSCRIBE send time on the arrivals.csv clock (negative: before t0)
  std::fs::write(
    format!("{}/subscribes.csv", cfg.out_dir),
    format!("t_s,request_id,track_alias,track\n{:.6},1,0,edge/{}\n", -t0.duration_since(t_sub).as_secs_f64(), cfg.sid),
  )?;
  let bytes_rx = Arc::new(AtomicU64::new(0));
  let bin = Arc::new(Mutex::new(std::io::BufWriter::new(std::fs::File::create(format!("{}/arrivals.bin", cfg.out_dir))?)));
  let csv = Arc::new(Mutex::new(std::fs::File::create(format!("{}/arrivals.csv", cfg.out_dir))?));
  writeln!(csv.lock().await, "t_s,group,subgroup,object,count,bytes")?;
  let c = conn.clone();
  let (rx_b, bin_c, csv_c) = (bytes_rx.clone(), bin.clone(), csv.clone());
  tokio::spawn(async move {
    let pending = Arc::new(RwLock::new(BTreeMap::new()));
    while let Ok(stream) = c.accept_uni().await {
      let (rx_b, bin, csv, pending) = (rx_b.clone(), bin_c.clone(), csv_c.clone(), pending.clone());
      tokio::spawn(async move {
        let h = RecvDataStream::new(stream, pending);
        let mut handler = &h;
        loop {
          let (next, obj) = handler.next_object().await;
          let Some(obj) = obj else { break };
          handler = next;
          let Some(p) = obj.payload else { continue };
          if p.len() < 4 {
            continue;
          }
          let t_us = t0.elapsed().as_micros() as u64;
          let n = u32::from_le_bytes(p[0..4].try_into().unwrap()) as usize;
          if p.len() < 4 + 4 * n {
            warn!("[view] short batch: {} bytes for {} Gaussians", p.len(), n);
            continue;
          }
          rx_b.fetch_add((p.len() - 4) as u64, Ordering::Relaxed);
          {
            let mut b = bin.lock().await;
            let _ = b.write_all(&t_us.to_le_bytes());
            let _ = b.write_all(&p[0..4 + 4 * n]);
          }
          let _ = writeln!(
            csv.lock().await,
            "{:.6},{},{},{},{},{}",
            t_us as f64 / 1e6,
            obj.location.group,
            obj.subgroup_id.unwrap_or(0),
            obj.location.object,
            n,
            p.len()
          );
        }
      });
    }
  });

  let bw_est = match bw_kind {
    Some(k) => Some(crate::estimates::spawn_bandwidth_reporter(conn.clone(), bytes_rx.clone(), k, &cfg.out_dir, t0)?),
    None => None,
  };

  // 4. pose: one object per trace frame at --fps, on one long-lived stream
  let alias = tokio::time::timeout(Duration::from_secs(10), alias_rx).await??;
  let stream = conn.open_uni().await?;
  let header = SubgroupHeader::new_with_explicit_id(alias, 0, 0, Some(128), true, false, true);
  let mut h = SendDataStream::new(Arc::new(Mutex::new(stream)), HeaderInfo::Subgroup { header }).await?;
  let mut tick = tokio::time::interval(Duration::from_secs_f64(1.0 / cfg.fps as f64));
  for (i, f) in trace.frames.iter().enumerate() {
    tick.tick().await;
    let mut p = Vec::with_capacity(96);
    p.extend_from_slice(&(i as f64 / cfg.fps as f64).to_le_bytes());
    p.extend_from_slice(&(i as u32).to_le_bytes());
    for row in f.transform_matrix {
      for v in row {
        p.extend_from_slice(&v.to_le_bytes());
      }
    }
    p.extend_from_slice(&trace.camera_angle_x.to_le_bytes());
    p.extend_from_slice(&bytes_rx.load(Ordering::Relaxed).to_le_bytes());
    p.extend_from_slice(&bw_est.as_ref().map_or(0.0, |e| f64::from_bits(e.load(Ordering::Relaxed))).to_le_bytes());
    let obj = SubgroupObject { object_id: i as u64, properties: Some(vec![]), object_status: None, payload: Some(Bytes::from(p)) };
    h.send_object(&Object::try_from_subgroup(obj, alias, 0, Some(0), Some(128))?, None).await?;
    h.flush().await?;
  }
  bin.lock().await.flush()?;
  info!(
    "[view] trace done: {} frames in {:.1} s, received {:.1} MB",
    trace.frames.len(),
    t0.elapsed().as_secs_f64(),
    bytes_rx.load(Ordering::Relaxed) as f64 / 1e6
  );
  drop(deliver_rs);
  Ok(())
}
