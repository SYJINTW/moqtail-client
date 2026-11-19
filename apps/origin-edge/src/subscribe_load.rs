//! Relay load test (`-c subscribe-load`): `--viewers` raw-QUIC sessions connect, then all at once each SUBSCRIBEs
//! `--tracks` tracks `tile_<k>_0_0_0` of `--namespace` (as a client-ranked viewer does at start), drains the data,
//! and sends one REQUEST_UPDATE per answered track every `--interval` ms until `--duration` s. Prints one JSON line
//! per viewer (answered, time of its last SUBSCRIBE_OK) and a summary line; exits non-zero if a SUBSCRIBE was not
//! answered within `--duration`. Publisher: `-c publish-namespace` on a dataset with those track names.

use crate::cli::Transport;
use crate::connection::MoqConnection;
use anyhow::Result;
use moqtail::model::common::location::Location;
use moqtail::model::common::tuple::{Tuple, TupleField};
use moqtail::model::control::constant::GroupOrder;
use moqtail::model::control::control_message::ControlMessage;
use moqtail::model::control::request_update::RequestUpdate;
use moqtail::model::control::subscribe::Subscribe;
use moqtail::model::parameter::message_parameter::MessageParameter;
use moqtail::transport::control_stream_handler::ControlStreamHandler;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

pub struct LoadConfig {
  pub server: String,
  /// 0: every viewer on `server`; else viewer v on 127.0.0.1:(this + v), as a relay with `--extra-ports` serves them
  pub viewer_port_base: u16,
  pub namespace: String,
  pub viewers: usize,
  pub tracks: usize,
  pub duration: Duration,
  pub update_interval: Duration,
  /// One more session on `server` SUBSCRIBEs every track first and keeps them (as a run's guard), so the viewers
  /// join tracks the relay already serves; it is not counted
  pub guard: bool,
}

pub async fn run(cfg: LoadConfig) -> Result<()> {
  let mut conns = Vec::new();
  for v in 0..cfg.viewers {
    let server = match cfg.viewer_port_base {
      0 => cfg.server.clone(),
      base => format!("moqt://127.0.0.1:{}", base as usize + v),
    };
    conns.push(MoqConnection::establish(&server, true, Transport::Quic).await?);
  }
  let guard = match cfg.guard {
    true => Some(MoqConnection::establish(&cfg.server, true, Transport::Quic).await?),
    false => None,
  };
  let cfg = Arc::new(cfg);
  let mut guard_task = None;
  if let Some(moq) = guard {
    let (t0, done) = (Instant::now(), Arc::new(AtomicUsize::new(0)));
    guard_task = Some(tokio::spawn(viewer(usize::MAX, moq, cfg.clone(), t0, t0 + 2 * cfg.duration, done.clone())));
    while done.load(Ordering::Relaxed) < cfg.tracks {
      anyhow::ensure!(t0.elapsed() < cfg.duration, "guard: {} of {} SUBSCRIBEs answered", done.load(Ordering::Relaxed), cfg.tracks);
      tokio::time::sleep(Duration::from_millis(50)).await;
    }
  }
  let t0 = Instant::now();
  let deadline = t0 + cfg.duration;
  let viewers: Vec<_> = conns
    .into_iter()
    .enumerate()
    .map(|(v, moq)| tokio::spawn(viewer(v, moq, cfg.clone(), t0, deadline, Arc::new(AtomicUsize::new(0)))))
    .collect();
  let mut worst = 0.0f64;
  let (mut answered, mut asked) = (0usize, 0usize);
  for h in viewers {
    let (n, last_s) = h.await?;
    answered += n;
    asked += cfg.tracks;
    worst = worst.max(last_s);
  }
  println!(
    "{{\"summary\":1,\"viewers\":{},\"tracks\":{},\"answered\":{},\"asked\":{},\"slowest_last_ok_s\":{:.3}}}",
    cfg.viewers, cfg.tracks, answered, asked, worst
  );
  if let Some(g) = guard_task {
    g.abort();
  }
  anyhow::ensure!(answered == asked, "{} of {} SUBSCRIBEs not answered within {:?}", asked - answered, asked, cfg.duration);
  Ok(())
}

/// One viewer: returns its answered SUBSCRIBEs and the time (s from the common start) of its last SUBSCRIBE_OK.
async fn viewer(
  v: usize, moq: MoqConnection, cfg: Arc<LoadConfig>, t0: Instant, deadline: Instant, done: Arc<AtomicUsize>,
) -> (usize, f64) {
  let conn = moq.connection.clone();
  let drain = conn.clone();
  tokio::spawn(async move {
    while let Ok(mut s) = drain.accept_uni().await {
      tokio::spawn(async move {
        let mut buf = vec![0u8; 64 << 10];
        while let Ok(Some(_)) = s.read(&mut buf).await {}
      });
    }
  });
  let next_req = Arc::new(AtomicU64::new(1));
  let tasks: Vec<_> = (0..cfg.tracks)
    .map(|k| {
      let (conn, cfg, next_req, done) = (conn.clone(), cfg.clone(), next_req.clone(), done.clone());
      tokio::spawn(async move {
        let req = next_req.fetch_add(1, Ordering::Relaxed);
        let sub = Subscribe::new_absolute_start(
          req,
          Tuple::from_utf8_path(&cfg.namespace),
          TupleField::from_utf8(&format!("tile_{k}_0_0_0")),
          Location::new(0, 0),
          vec![
            MessageParameter::new_subscriber_priority((k % 256) as u8),
            MessageParameter::new_group_order(GroupOrder::Ascending),
            MessageParameter::new_forward(true),
          ],
        );
        let reply = tokio::time::timeout_at(deadline.into(), ControlStreamHandler::subscribe(&conn, sub)).await;
        let Ok(Ok((mut rs, _ok))) = reply else {
          return None;
        };
        let answered_s = t0.elapsed().as_secs_f64();
        done.fetch_add(1, Ordering::Relaxed);
        // priority updates as the client-ranked viewer's tick loop sends them, until the run ends
        let mut tick = tokio::time::interval(cfg.update_interval);
        let mut prio = (k % 256) as u8;
        while tokio::time::timeout_at(deadline.into(), tick.tick()).await.is_ok() {
          prio = prio.wrapping_add(1);
          let up = RequestUpdate::new(next_req.fetch_add(1, Ordering::Relaxed), req, vec![MessageParameter::new_subscriber_priority(prio)]);
          if rs.send(&ControlMessage::RequestUpdate(Box::new(up))).await.is_err() {
            break;
          }
        }
        Some(answered_s)
      })
    })
    .collect();
  let mut answered = Vec::new();
  for t in tasks {
    if let Ok(Some(s)) = t.await {
      answered.push(s);
    }
  }
  answered.sort_by(f64::total_cmp);
  let last = answered.last().copied().unwrap_or(f64::NAN);
  let median = answered.get(answered.len() / 2).copied().unwrap_or(f64::NAN);
  println!(
    "{{\"viewer\":{v},\"answered\":{},\"asked\":{},\"median_ok_s\":{median:.3},\"last_ok_s\":{last:.3}}}",
    answered.len(),
    cfg.tracks
  );
  drop(moq);
  (answered.len(), if answered.len() < cfg.tracks { f64::INFINITY } else { last })
}
