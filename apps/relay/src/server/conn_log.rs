//! `--conn-log`: one CSV row every 50 ms per session connection (raw QUIC and WebTransport alike): the congestion controller's
//! view of the link, and the datagrams and bytes quinn received (`udp_rx_datagrams`, `udp_rx_bytes`; against the sender's
//! `udp_tx_bytes` they tell real drops from losses declared for packets that came, and on the server's connection `udp_rx_bytes`
//! is what the server sent the relay).
use crate::server::config::AppConfig;
use moqtail::transport::connection::TransportConnection;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

static HEADER_WRITTEN: AtomicBool = AtomicBool::new(false);

pub const HEADER: &str = "epoch_ms,connection,local_port,peer,rtt_ms,cwnd_bytes,bbr_pacing_rate_bps,bandwidth_estimate_bps,quinn_pacer_rate_bps,udp_tx_bytes,lost_packets,congestion_events,udp_rx_datagrams,packet_threshold,spurious_packet_threshold_losses,udp_rx_bytes,pacer_discarded_bytes,pacer_discarded_late_bytes,pacer_late_wakes,pacer_late_us,pacer_given_up_bytes\n";

/// One log row's values, in the column order of `HEADER`.
struct Sample {
  ms: u64,
  connection_id: usize,
  local_port: u16,
  peer: String,
  rtt_ms: f64,
  cwnd: u64,
  pacing_rate: Option<u64>,
  delivery_rate: Option<u64>,
  pacer_rate: u64,
  udp_tx_bytes: u64,
  lost_packets: u64,
  congestion_events: u64,
  udp_rx_datagrams: u64,
  packet_threshold: u64,
  spurious_losses: u64,
  udp_rx_bytes: u64,
  pacer_discarded_bytes: u64,
  pacer_discarded_late_bytes: u64,
  pacer_late_wakes: u64,
  pacer_late_us: u64,
  pacer_given_up_bytes: u64,
}

impl Sample {
  fn row(&self) -> String {
    let opt = |v: Option<u64>| v.map(|v| v.to_string()).unwrap_or_default();
    format!(
      "{},{},{},{},{:.3},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n",
      self.ms, self.connection_id, self.local_port, self.peer, self.rtt_ms, self.cwnd, opt(self.pacing_rate), opt(self.delivery_rate),
      self.pacer_rate, self.udp_tx_bytes, self.lost_packets, self.congestion_events, self.udp_rx_datagrams, self.packet_threshold,
      self.spurious_losses, self.udp_rx_bytes, self.pacer_discarded_bytes, self.pacer_discarded_late_bytes,
      self.pacer_late_wakes, self.pacer_late_us, self.pacer_given_up_bytes
    )
  }
}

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
      let p = stats.path;
      let row = Sample {
        ms: moqtail::log::epoch_ms(),
        connection_id,
        local_port,
        peer: peer.to_string(),
        rtt_ms: p.rtt.as_secs_f64() * 1e3,
        cwnd: p.cwnd,
        pacing_rate: p.pacing_rate,
        delivery_rate: p.delivery_rate,
        // the rate quinn's pacer releases: the controller's pacing rate (BBR), else 1.25 x cwnd / RTT
        pacer_rate: p.pacing_rate.filter(|&r| r > 0).unwrap_or((p.cwnd as f64 * 8.0 * 1.25 / p.rtt.as_secs_f64().max(1e-6)) as u64),
        udp_tx_bytes: stats.udp_tx.bytes,
        lost_packets: p.lost_packets,
        congestion_events: p.congestion_events,
        udp_rx_datagrams: stats.udp_rx.datagrams, // received by quinn: with the sender's udp_tx it tells real drops from declared losses
        packet_threshold: p.packet_threshold, // QUIC reordering threshold now: quinn's default (3) until a loss it declared turned out to be reordering
        spurious_losses: p.spurious_packet_threshold_losses, // packets declared lost by that threshold alone and acked later
        udp_rx_bytes: stats.udp_rx.bytes,
        // send credit quinn's pacer dropped because its bucket was not drained in time; the late part: at refills that ended a
        // pacing wait at or after its deadline (lateness beyond the pacer's catch-up), with the count of such refills and their
        // summed time past the deadline; the given-up part: kept from a late wake, then the window closed or nothing was to
        // send (quinn-proto `PacerCounters`)
        pacer_discarded_bytes: p.pacer_discarded_bytes,
        pacer_discarded_late_bytes: p.pacer_discarded_late_bytes,
        pacer_late_wakes: p.pacer_late_wakes,
        pacer_late_us: p.pacer_late.as_micros() as u64,
        pacer_given_up_bytes: p.pacer_given_up_bytes,
      }
      .row();
      let _ = file.write_all(row.as_bytes());
      if closed.load(Ordering::Relaxed) {
        return;
      }
    }
  });
}

#[cfg(test)]
mod tests {
  use super::*;

  /// Every column of the header carries the value of its own name (distinct values, so a swapped pair fails).
  #[test]
  fn row_fields_follow_the_header() {
    let s = Sample {
      ms: 1, connection_id: 2, local_port: 3, peer: "p".into(), rtt_ms: 4.0, cwnd: 5, pacing_rate: Some(6), delivery_rate: Some(7),
      pacer_rate: 8, udp_tx_bytes: 9, lost_packets: 10, congestion_events: 11, udp_rx_datagrams: 12, packet_threshold: 13,
      spurious_losses: 14, udp_rx_bytes: 15, pacer_discarded_bytes: 16,
      pacer_discarded_late_bytes: 17, pacer_late_wakes: 18, pacer_late_us: 19,
      pacer_given_up_bytes: 20,
    };
    let want = [
      ("epoch_ms", "1"), ("connection", "2"), ("local_port", "3"), ("peer", "p"), ("rtt_ms", "4.000"), ("cwnd_bytes", "5"),
      ("bbr_pacing_rate_bps", "6"), ("bandwidth_estimate_bps", "7"), ("quinn_pacer_rate_bps", "8"), ("udp_tx_bytes", "9"),
      ("lost_packets", "10"), ("congestion_events", "11"), ("udp_rx_datagrams", "12"), ("packet_threshold", "13"),
      ("spurious_packet_threshold_losses", "14"), ("udp_rx_bytes", "15"), ("pacer_discarded_bytes", "16"),
      ("pacer_discarded_late_bytes", "17"), ("pacer_late_wakes", "18"), ("pacer_late_us", "19"),
      ("pacer_given_up_bytes", "20"),
    ];
    let names: Vec<_> = HEADER.trim_end().split(',').collect();
    let row = s.row();
    let values: Vec<_> = row.trim_end().split(',').collect();
    assert_eq!(names, want.iter().map(|w| w.0).collect::<Vec<_>>());
    assert_eq!(values, want.iter().map(|w| w.1).collect::<Vec<_>>());
  }
}
