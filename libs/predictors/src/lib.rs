//! Bandwidth estimate and viewport predictor (L3GS, MobiCom'25, arXiv 2504.05517 §3.3-3.4), shared by the client and
//! the server's edge sender. No I/O.

pub mod bandwidth;
pub mod viewport;
pub mod link_rate;
pub mod names;

/// Header of a server batch (edge.rs): pose_frame u32, count u32, tiling hash u32. Bytes counted on both sides
/// (bandwidth, the selector's backlog) leave it out.
pub const BATCH_HEADER_BYTES: usize = 12;

/// FNV-1a (32 bit) of a dataset's tile offsets (catalog `index_offsets`, little-endian u64): the server writes it into
/// every batch, the client compares it with its own catalog's, so both read the same dataset and tiling.
pub fn tiling_hash(offsets: &[u64]) -> u32 {
  offsets.iter().flat_map(|o| o.to_le_bytes()).fold(0x811c_9dc5u32, |h, b| (h ^ b as u32).wrapping_mul(0x0100_0193))
}
