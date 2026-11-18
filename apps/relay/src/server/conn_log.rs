//! `--conn-log`: one CSV row per raw-QUIC connection every 50 ms: the congestion controller's view of the link, and the
//! datagrams quinn received (against the sender's count they tell real drops from losses declared for packets that came).
use crate::server::config::AppConfig;
use moqtail::transport::connection::TransportConnection;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

static HEADER_WRITTEN: AtomicBool = AtomicBool::new(false);

pub const HEADER: &str = "epoch_ms,connection,local_port,peer,rtt_ms,cwnd_bytes,bbr_pacing_rate_bps,bandwidth_estimate_bps,quinn_pacer_rate_bps,udp_tx_bytes,lost_packets,congestion_events,udp_rx_datagrams,packet_threshold,spurious_packet_threshold_losses\n";

pub fn spawn(cfg: &'static AppConfig, connection_id: usize, local_port: u16, connection: TransportConnection, closed: Arc<AtomicBool>) {
  let Some(path) = cfg.conn_log.clone() else { return };
  // A thread of its own, not a runtime task: a write that waits for the disk stalls only this log.
  std::thread::spawn(move || {
    let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(&path) else { return };
    if !HEADER_WRITTEN.swap(true, Ordering::SeqCst) {
      let _ = file.write_all(HEADER.as_bytes());
    }
    let peer = connection.remote_address();
    loop {
      std::thread::sleep(Duration::from_millis(50));
      let stats = connection.quic_stats();
      let ms = moqtail::log::epoch_ms();
      let p = stats.path;
      let opt = |v: Option<u64>| v.map(|v| v.to_string()).unwrap_or_default();
      let row = format!(
        "{ms},{connection_id},{local_port},{peer},{:.3},{},{},{},{},{},{},{},{},{},{}\n",
        p.rtt.as_secs_f64() * 1e3,
        p.cwnd,
        opt(p.pacing_rate),
        opt(p.delivery_rate),
        // the rate quinn's pacer releases: the controller's pacing rate (BBR), else 1.25 x cwnd / RTT
        p.pacing_rate.filter(|&r| r > 0).unwrap_or((p.cwnd as f64 * 8.0 * 1.25 / p.rtt.as_secs_f64().max(1e-6)) as u64),
        stats.udp_tx.bytes,
        p.lost_packets,
        p.congestion_events,
        stats.udp_rx.datagrams, // received by quinn: with the sender's udp_tx it tells real drops from declared losses
        p.packet_threshold,     // QUIC reordering threshold now: quinn's default (3) until a loss it declared turned out to be reordering
        p.spurious_packet_threshold_losses // packets declared lost by that threshold alone and acked later
      );
      let _ = file.write_all(row.as_bytes());
      if closed.load(Ordering::Relaxed) {
        return;
      }
    }
  });
}
