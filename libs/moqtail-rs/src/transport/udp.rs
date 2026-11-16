//! The UDP socket under every QUIC and WebTransport endpoint (relay, server, client). Linux's default 208 KB receive
//! buffer drops whatever arrives while the reader is a few ms late (at 400 Mbit/s, 4 ms fill it), such as the server's
//! data at the relay or the relay's ACKs at the server.
use std::net::{SocketAddr, UdpSocket};
use wtransport::quinn;

/// quic-go's recommended limit (github.com/quic-go/quic-go/wiki/UDP-Buffer-Sizes).
const RECV_BUFFER_BYTES: usize = 7_500_000;

/// A QUIC endpoint on `quic_socket(addr)`; `server_config` for one that accepts connections.
pub fn quic_endpoint(addr: SocketAddr, server_config: Option<quinn::ServerConfig>) -> std::io::Result<quinn::Endpoint> {
  let runtime = quinn::default_runtime().ok_or_else(|| std::io::Error::other("no async runtime for the QUIC endpoint"))?;
  quinn::Endpoint::new(quinn::EndpointConfig::default(), server_config, quic_socket(addr)?, runtime)
}

/// A UDP socket bound to `addr` (an IPv6 address also takes IPv4, as wtransport's `InAddrAnyDual`) with a
/// `RECV_BUFFER_BYTES` receive buffer; quinn-udp sets the rest when the endpoint wraps it. Linux caps the request at
/// net.core.rmem_max without an error, keeps twice the capped value and reports what it keeps (socket(7)), so a capped
/// buffer is an error here (Linux only: elsewhere the size read back is the size set).
pub fn quic_socket(addr: SocketAddr) -> std::io::Result<UdpSocket> {
  let socket = socket2::Socket::new(socket2::Domain::for_address(addr), socket2::Type::DGRAM, Some(socket2::Protocol::UDP))?;
  if addr.is_ipv6() {
    socket.set_only_v6(false)?;
  }
  socket.set_recv_buffer_size(RECV_BUFFER_BYTES)?;
  let kept = socket.recv_buffer_size()?;
  if cfg!(target_os = "linux") && capped(kept) {
    return Err(std::io::Error::other(format!(
      "UDP receive buffer capped at {} B: run `echo net.core.rmem_max={RECV_BUFFER_BYTES} | sudo tee /etc/sysctl.d/90-gsmoqt-udp.conf && sudo sysctl --system`",
      kept / 2
    )));
  }
  socket.bind(&addr.into())?;
  Ok(socket.into())
}

fn capped(kept: usize) -> bool {
  kept / 2 < RECV_BUFFER_BYTES
}

#[cfg(test)]
mod tests {
  #[test]
  fn a_capped_receive_buffer_is_refused() {
    assert!(super::capped(425_984)); // Linux's default rmem_max 212 992, kept twice
    assert!(super::capped(8_388_608)); // rmem_max 4 MiB
    assert!(super::capped(14_999_998)); // rmem_max 7 499 999
    assert!(!super::capped(15_000_000)); // rmem_max 7.5 MB
  }
}
