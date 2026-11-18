//! SPZ (Niantic's library, vendored: `build.rs`) for our objects: `encode` turns n Gaussians (rows of 59 f32, PLY order without normals)
//! into one self-contained blob, `decode` turns it back. Settings (SH bits) come from config/gsmoqt.yaml `transport.codec`.
use std::os::raw::c_int;

pub const ROW_FLOATS: usize = 59;

unsafe extern "C" {
  fn spz_shim_encode(rows: *const f32, n: usize, sh1: c_int, sh_rest: c_int, out: *mut *mut u8, out_len: *mut usize) -> c_int;
  fn spz_shim_decode(data: *const u8, len: usize, rows: *mut f32, n_max: usize, n: *mut usize) -> c_int;
  fn spz_shim_free(p: *mut u8);
}

/// Rows (n x 59 floats, row-major) -> SPZ blob.
pub fn encode(rows: &[f32], sh1_bits: u8, sh_rest_bits: u8) -> Result<Vec<u8>, String> {
  assert_eq!(rows.len() % ROW_FLOATS, 0, "rows must be a multiple of 59 floats");
  let (mut p, mut len) = (std::ptr::null_mut(), 0usize);
  let rc = unsafe { spz_shim_encode(rows.as_ptr(), rows.len() / ROW_FLOATS, sh1_bits as c_int, sh_rest_bits as c_int, &mut p, &mut len) };
  if rc != 0 {
    return Err(format!("spz encode failed ({rc})"));
  }
  let v = unsafe { std::slice::from_raw_parts(p, len) }.to_vec();
  unsafe { spz_shim_free(p) };
  Ok(v)
}

/// SPZ blob -> rows (n x 59 floats); at most `max_rows` Gaussians.
pub fn decode(blob: &[u8], max_rows: usize) -> Result<Vec<f32>, String> {
  let mut rows = vec![0f32; max_rows * ROW_FLOATS];
  let mut n = 0usize;
  let rc = unsafe { spz_shim_decode(blob.as_ptr(), blob.len(), rows.as_mut_ptr(), max_rows, &mut n) };
  if rc != 0 {
    return Err(format!("spz decode failed ({rc})"));
  }
  rows.truncate(n * ROW_FLOATS);
  Ok(rows)
}

#[cfg(test)]
mod tests {
  use super::*;

  fn rows(n: usize) -> Vec<f32> {
    (0..n * ROW_FLOATS).map(|i| (((i * 2654435761) % 1000) as f32) / 500.0 - 1.0).collect()
  }

  #[test]
  fn round_trip_keeps_geometry_and_is_smaller_than_raw() {
    let r = rows(1024);
    let b = encode(&r, 5, 4).unwrap();
    assert!(b.len() < 1024 * 236);
    let d = decode(&b, 2048).unwrap();
    assert_eq!(d.len(), r.len());
    for i in 0..1024 {
      for k in 0..3 {
        assert!((d[i * 59 + k] - r[i * 59 + k]).abs() < 1e-3, "position {i} {k}");
      }
      assert!((d[i * 59 + 51] - r[i * 59 + 51]).abs() < 0.05, "opacity {i}");
    }
  }

  #[test]
  fn sh_bits_change_size() {
    let r = rows(1024);
    assert!(encode(&r, 8, 8).unwrap().len() > encode(&r, 5, 4).unwrap().len());
  }

  /// Rows 0-2047 of data/bicycle_client_tiles_file_order/tile_0_0_0/tile_0_0_0.ply; their two objects coded are
  /// BLOBS_FIXTURE (u32 size, blob per object), equal to the first two of the dataset's
  /// data/bicycle_client_tiles_file_order_spz8-8/tile_0_0_0/tile_0_0_0_0.spzo (coded by the unmodified library).
  const ROWS_FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/bicycle_tile0_rows_2048.f32");
  const BLOBS_FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/bicycle_tile0_8_8.spz");

  fn fixture_rows() -> Vec<f32> {
    std::fs::read(ROWS_FIXTURE).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
  }

  /// The fixture's two objects, SPZ 8/8 as every run sends them.
  fn fixture_blobs() -> Vec<u8> {
    let mut out = Vec::new();
    for obj in fixture_rows().chunks(1024 * ROW_FLOATS) {
      let b = encode(obj, 8, 8).unwrap();
      out.extend_from_slice(&(b.len() as u32).to_le_bytes());
      out.extend_from_slice(&b);
    }
    out
  }

  /// Writes the reference blobs from Niantic's unmodified source only:
  /// `SPZ_SRC=/mnt/data1/samk/gs-quic/third_party/spz cargo test -p spz-sys -- --ignored write_reference_blobs`
  #[test]
  #[ignore]
  fn write_reference_blobs() {
    assert!(std::env::var("SPZ_SRC").is_ok(), "the reference comes from the unmodified library: set SPZ_SRC");
    std::fs::write(BLOBS_FIXTURE, fixture_blobs()).unwrap();
  }

  /// The vendored library's encoder changes how it runs, never the bytes: client-ranked datasets and earlier runs were
  /// coded with the unmodified library.
  #[test]
  fn encode_is_byte_identical_to_the_unmodified_library() {
    assert!(fixture_blobs() == std::fs::read(BLOBS_FIXTURE).unwrap());
  }
}
