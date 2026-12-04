//! `--conn-log`: one CSV row every 50 ms per session connection (raw QUIC and WebTransport alike): the congestion controller's
//! view of the link, and the datagrams and bytes quinn received (`udp_rx_datagrams`, `udp_rx_bytes`; against the sender's
//! `udp_tx_bytes` they tell real drops from losses declared for packets that came, and on the server's connection `udp_rx_bytes`
//! is what the server sent the relay), and quinn's counts of the QUIC flow-control frames sent and received.
use crate::server::config::AppConfig;
use moqtail::transport::connection::TransportConnection;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

static HEADER_WRITTEN: AtomicBool = AtomicBool::new(false);

pub const HEADER: &str = "epoch_ms,connection,local_port,peer,rtt_ms,cwnd_bytes,bbr_pacing_rate_bps,bandwidth_estimate_bps,quinn_pacer_rate_bps,udp_tx_bytes,lost_packets,congestion_events,udp_rx_datagrams,packet_threshold,spurious_packet_threshold_losses,udp_rx_bytes,pacer_discarded_bytes,pacer_discarded_late_bytes,pacer_late_wakes,pacer_late_us,pacer_given_up_bytes,tx_streams_blocked_uni,rx_max_streams_uni,tx_data_blocked,tx_stream_data_blocked,rx_max_data,rx_max_stream_data,rx_stop_sending,rx_reset_stream,tx_reset_stream,send_credit_bytes,buffered_bytes,uni_streams_left,resets_waiting,priority_updates_waiting,uni_streams_sending,uni_streams_stopped,uni_streams_finished,stream_data_written\n";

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
  flow: [u64; 18],
}

impl Sample {
  fn row(&self) -> String {
    let opt = |v: Option<u64>| v.map(|v| v.to_string()).unwrap_or_default();
    format!(
      "{},{},{},{},{:.3},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n",
      self.ms, self.connection_id, self.local_port, self.peer, self.rtt_ms, self.cwnd, opt(self.pacing_rate), opt(self.delivery_rate),
      self.pacer_rate, self.udp_tx_bytes, self.lost_packets, self.congestion_events, self.udp_rx_datagrams, self.packet_threshold,
      self.spurious_losses, self.udp_rx_bytes, self.pacer_discarded_bytes, self.pacer_discarded_late_bytes,
      self.pacer_late_wakes, self.pacer_late_us, self.pacer_given_up_bytes, self.flow.map(|v| v.to_string()).join(",")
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
        // send credit quinn's pacer dropped because its bucket was not drained in time; the late part: although pacing alone
        // held the sender (lateness beyond the pacer's catch-up); the wakes from a pacing wait at or after its deadline and
        // their summed time past it; the given-up part: kept for a late sender, then the window closed or nothing was to send
        // (quinn-proto `PacerCounters`)
        pacer_discarded_bytes: p.pacer_discarded_bytes,
        pacer_discarded_late_bytes: p.pacer_discarded_late_bytes,
        pacer_late_wakes: p.pacer_late_wakes,
        pacer_late_us: p.pacer_late.as_micros() as u64,
        pacer_given_up_bytes: p.pacer_given_up_bytes,
        // QUIC flow-control frames so far (quinn `FrameStats`): what tells a sender held by the peer's stream count
        // (STREAMS_BLOCKED sent, MAX_STREAMS received) from one held by its data windows (DATA_BLOCKED, STREAM_DATA_BLOCKED
        // sent; MAX_DATA, MAX_STREAM_DATA received), and how the peer ends streams (STOP_SENDING, RESET_STREAM received); then
        // the sender's state now: connection window left for stream writes, bytes written and not acknowledged, one-way
        // streams it may still open
        flow: {
          let (tx, rx) = (stats.frame_tx, stats.frame_rx);
          // resets and priority updates waiting now for a data stream's lock (all viewers): its writer holds it while a write waits
          let waiting = crate::server::client::STREAM_LOCK_WAITERS.each_ref().map(|w| w.load(Ordering::Relaxed) as u64);
          [tx.streams_blocked_uni, rx.max_streams_uni, tx.data_blocked, tx.stream_data_blocked, rx.max_data, rx.max_stream_data, rx.stop_sending, rx.reset_stream, tx.reset_stream, p.send_credit, p.buffered_data, p.uni_streams_left, waiting[0], waiting[1], p.uni_streams_by_state[0], p.uni_streams_by_state[1], p.uni_streams_by_state[2], p.stream_data_written]
        },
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
      flow: [21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38],
    };
    let want = [
      ("epoch_ms", "1"), ("connection", "2"), ("local_port", "3"), ("peer", "p"), ("rtt_ms", "4.000"), ("cwnd_bytes", "5"),
      ("bbr_pacing_rate_bps", "6"), ("bandwidth_estimate_bps", "7"), ("quinn_pacer_rate_bps", "8"), ("udp_tx_bytes", "9"),
      ("lost_packets", "10"), ("congestion_events", "11"), ("udp_rx_datagrams", "12"), ("packet_threshold", "13"),
      ("spurious_packet_threshold_losses", "14"), ("udp_rx_bytes", "15"), ("pacer_discarded_bytes", "16"),
      ("pacer_discarded_late_bytes", "17"), ("pacer_late_wakes", "18"), ("pacer_late_us", "19"),
      ("pacer_given_up_bytes", "20"), ("tx_streams_blocked_uni", "21"), ("rx_max_streams_uni", "22"), ("tx_data_blocked", "23"),
      ("tx_stream_data_blocked", "24"), ("rx_max_data", "25"), ("rx_max_stream_data", "26"), ("rx_stop_sending", "27"),
      ("rx_reset_stream", "28"), ("tx_reset_stream", "29"), ("send_credit_bytes", "30"), ("buffered_bytes", "31"),
      ("uni_streams_left", "32"), ("resets_waiting", "33"), ("priority_updates_waiting", "34"), ("uni_streams_sending", "35"), ("uni_streams_stopped", "36"), ("uni_streams_finished", "37"), ("stream_data_written", "38"),
    ];
    let names: Vec<_> = HEADER.trim_end().split(',').collect();
    let row = s.row();
    let values: Vec<_> = row.trim_end().split(',').collect();
    assert_eq!(names, want.iter().map(|w| w.0).collect::<Vec<_>>());
    assert_eq!(values, want.iter().map(|w| w.1).collect::<Vec<_>>());
  }
}
