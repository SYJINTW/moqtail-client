//! The delivery catalog and how a client turns tile quality into MoQ subscriber priorities per track (MoQSplat Eq. 1 and
//! `--delivery`). Pure: no transport.

use serde::Deserialize;

/// What `--delivery` asks the priorities of.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "clap", derive(clap::ValueEnum))]
pub enum Delivery {
  /// Every tile subscribed at once, priority = rank of the tile quality
  Rank,
  /// Every tile subscribed, priority = rank of tile quality x (next object's weight / tile weight)
  Share,
  /// Every tile subscribed, priority = rank of the next object's weight (no tile quality model); tiles out of view last
  Weight,
  /// --tiles-in-flight tiles at equal priority, each sent to the end; a freed slot takes the best quality per byte
  Window,
  /// LTS-like: whole tiles in view, by rank, as many as one 500 ms window's budget holds at the relay's QUIC rate toward the client
  Whole,
}

#[derive(Deserialize, Clone)]
pub struct Group {
  pub centroid: [f64; 3],
}

#[derive(Deserialize, Clone)]
pub struct Catalog {
  pub track_names: Vec<String>,
  pub groups: Vec<Group>,
  pub n_layers: usize,
  pub row_bytes: u64,
  pub header_bytes: Vec<u64>,
  pub index_offsets: Vec<u64>,
  #[serde(default)]
  pub gaussians_per_object: u64,
  /// Per track: the weight of each object and of the whole track
  #[serde(default)]
  pub object_weight: Vec<Vec<f64>>,
  #[serde(default)]
  pub track_weight: Vec<f64>,
  /// SPZ-coded dataset: bytes per track, and per track the cumulative bytes at the end of each object. Empty = raw rows.
  #[serde(default)]
  pub coded_bytes: Vec<u64>,
  #[serde(default)]
  pub object_end_bytes: Vec<Vec<u64>>,
}

impl Catalog {
  /// Total bytes of every track.
  pub fn sizes(&self) -> Vec<u64> {
    (0..self.track_names.len()).map(|i| self.track_bytes(i)).collect()
  }

  /// Total bytes of track i on the wire.
  pub fn track_bytes(&self, i: usize) -> u64 {
    match self.coded_bytes.get(i) {
      Some(&b) => b,
      None => self.header_bytes[i] + (self.index_offsets[i + 1] - self.index_offsets[i]) * self.row_bytes,
    }
  }

  /// Gaussians in object `obj` of track i, whose payload is `len` bytes.
  pub fn rows_in_object(&self, i: usize, obj: u64, len: u64) -> u64 {
    if self.coded_bytes.get(i).is_some() {
      let total = self.index_offsets[i + 1] - self.index_offsets[i];
      self.gaussians_per_object.min(total.saturating_sub(obj * self.gaussians_per_object))
    } else {
      let header = if obj == 0 { self.header_bytes[i] } else { 0 };
      len.saturating_sub(header) / self.row_bytes
    }
  }

  /// Gaussians of track i received completely after `got` bytes.
  pub fn rows_received(&self, i: usize, got: u64) -> u64 {
    match self.object_end_bytes.get(i) {
      Some(ends) => (ends.partition_point(|&e| e <= got) as u64 * self.gaussians_per_object)
        .min(self.index_offsets[i + 1] - self.index_offsets[i]), // the last object is short
      None => got.saturating_sub(self.header_bytes[i]) / self.row_bytes,
    }
  }
}

/// MoQ priority per track for --delivery (None = not requested now). `track[g]` = the track taken for tile g,
/// `got[i]` = bytes received on track i, `asked[i]` = SUBSCRIBE sent.
/// `in_view[g]` (tile g in view; `--delivery weight`, which has no q̂ to hold out-of-view tiles back): out-of-view tiles go last.
pub fn delivery_priorities(
  mode: Delivery, window: usize, q: &[f64], cat: &Catalog, size: &[u64], track: &[usize], got: &[u64], asked: &[bool], in_view: &[bool],
) -> Vec<Option<u8>> {
  let n = cat.track_names.len();
  let mut out = vec![None; n];
  let open: Vec<usize> = track.iter().copied().filter(|&i| got[i] < size[i]).collect();
  let rank_to_prio = |vals: Vec<(usize, f64)>, out: &mut Vec<Option<u8>>| {
    let mut v = vals;
    let last = |i: usize| mode == Delivery::Weight && !in_view.get(i / cat.n_layers).copied().unwrap_or(true);
    v.sort_by(|a, b| last(a.0).cmp(&last(b.0)).then(b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)));
    let m = v.len().max(2) - 1;
    for (r, (i, _)) in v.into_iter().enumerate() {
      out[i] = Some((255.0 * r as f64 / m as f64).round() as u8);
    }
  };
  match mode {
    Delivery::Share | Delivery::Weight => {
      let vals = open
        .iter()
        .map(|&i| {
          let g = i / cat.n_layers;
          let rows = cat.rows_received(i, got[i]);
          let ow = &cat.object_weight[i];
          let w = ow[((rows / cat.gaussians_per_object.max(1)) as usize).min(ow.len() - 1)];
          (i, if mode == Delivery::Share { q[g] * w / cat.track_weight[i].max(1e-30) } else { w })
        })
        .collect();
      rank_to_prio(vals, &mut out);
    }
    Delivery::Window => {
      let busy = open.iter().filter(|&&i| asked[i]).count();
      let mut cand: Vec<(usize, f64)> =
        open.iter().filter(|&&i| !asked[i]).map(|&i| (i, q[i / cat.n_layers] / size[i] as f64)).collect();
      cand.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
      for &i in open.iter().filter(|&&i| asked[i]) {
        out[i] = Some(128);
      }
      for (i, _) in cand.into_iter().take(window.saturating_sub(busy)) {
        out[i] = Some(128);
      }
    }
    Delivery::Rank | Delivery::Whole => unreachable!("{mode:?} has no per-track delivery priorities"),
  }
  out
}

/// Paper Eq. 1, mapped to a MoQ subscriber priority. c2w is the trace row (NeRF: camera looks along −z).
pub fn priority(c2w: &[[f32; 4]; 4], centroid: &[f64; 3], w_d: f64, w_a: f64, d_max: f64) -> u8 {
  let pos = [c2w[0][3] as f64, c2w[1][3] as f64, c2w[2][3] as f64];
  let fwd = [-c2w[0][2] as f64, -c2w[1][2] as f64, -c2w[2][2] as f64];
  let v = [centroid[0] - pos[0], centroid[1] - pos[1], centroid[2] - pos[2]];
  let d = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
  let fn_ = (fwd[0] * fwd[0] + fwd[1] * fwd[1] + fwd[2] * fwd[2]).sqrt();
  let cos = if d < 1e-9 { 1.0 } else { (v[0] * fwd[0] + v[1] * fwd[1] + v[2] * fwd[2]) / (d * fn_) };
  let dp = w_d * (1.0 - d.min(d_max) / d_max).max(0.0) + w_a * cos.max(0.0);
  (255.0 * (1.0 - dp / (w_d + w_a))).round().clamp(0.0, 255.0) as u8
}

#[cfg(test)]
mod tests {
  use super::{Catalog, Delivery, delivery_priorities, priority};
  /// Tile 0 weighs 1.0 and is out of view, tile 1 weighs 0.1 and is in view: `--delivery weight` asks for tile 1 first
  /// (without the view gate tile 0 goes first); `--delivery share` does not look at the view.
  #[test]
  fn weight_delivery_puts_tiles_out_of_view_last() {
    let cat: Catalog = serde_json::from_str(
      r#"{"track_names":["a","b"],"groups":[],"n_layers":1,"row_bytes":236,"header_bytes":[0,0],"index_offsets":[0,10,20],
          "gaussians_per_object":10,"object_weight":[[1.0],[0.1]],"track_weight":[1.0,0.1]}"#,
    )
    .unwrap();
    let prio = |mode, in_view: &[bool]| delivery_priorities(mode, 0, &[1.0, 1.0], &cat, &[100, 100], &[0, 1], &[0, 0], &[false; 2], in_view);
    assert_eq!(prio(Delivery::Weight, &[false, true]), vec![Some(255), Some(0)]);
    assert_eq!(prio(Delivery::Weight, &[true, true]), vec![Some(0), Some(255)]);
    assert_eq!(prio(Delivery::Share, &[false, true]), vec![Some(0), Some(255)]);
  }

  #[test]
  fn coded_track_progress_counts_whole_objects() {
    let cat: Catalog = serde_json::from_str(
      r#"{"track_names":["t"],"groups":[],"n_layers":1,"row_bytes":236,"header_bytes":[100],"index_offsets":[0,2500],
          "gaussians_per_object":1024,"coded_bytes":[70],"object_end_bytes":[[30,60,70]]}"#,
    )
    .unwrap();
    assert_eq!(cat.track_bytes(0), 70);
    assert_eq!(cat.rows_received(0, 29), 0);
    assert_eq!(cat.rows_received(0, 30), 1024);
    assert_eq!(cat.rows_received(0, 69), 2048);
    assert_eq!(cat.rows_received(0, 70), 2500); // all three objects, the last one short
  }

  #[test]
  fn raw_track_progress_is_rows() {
    let cat: Catalog = serde_json::from_str(
      r#"{"track_names":["t"],"groups":[],"n_layers":1,"row_bytes":236,"header_bytes":[100],"index_offsets":[0,10]}"#,
    )
    .unwrap();
    assert_eq!(cat.track_bytes(0), 100 + 10 * 236);
    assert_eq!(cat.rows_received(0, 100 + 3 * 236 + 5), 3);
  }

  #[test]
  fn rows_logged_per_object() {
    let raw: Catalog = serde_json::from_str(
      r#"{"track_names":["t"],"groups":[],"n_layers":1,"row_bytes":236,"header_bytes":[100],"index_offsets":[0,10]}"#,
    )
    .unwrap();
    assert_eq!(raw.rows_in_object(0, 0, 100 + 4 * 236), 4); // first object carries the PLY header
    assert_eq!(raw.rows_in_object(0, 1, 6 * 236), 6);
    let coded: Catalog = serde_json::from_str(
      r#"{"track_names":["t"],"groups":[],"n_layers":1,"row_bytes":236,"header_bytes":[100],"index_offsets":[0,2500],
          "gaussians_per_object":1024,"coded_bytes":[70],"object_end_bytes":[[30,60,70]]}"#,
    )
    .unwrap();
    assert_eq!(coded.rows_in_object(0, 0, 30), 1024);
    assert_eq!(coded.rows_in_object(0, 2, 10), 2500 - 2048); // last object holds the remainder
  }

  // camera at origin looking along −z (identity c2w)
  const EYE: [[f32; 4]; 4] = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]];

  #[test]
  fn eq1_extremes() {
    assert_eq!(priority(&EYE, &[0.0, 0.0, -1e-6], 0.5, 0.5, 50.0), 0); // on top of it, dead ahead
    assert_eq!(priority(&EYE, &[0.0, 0.0, 100.0], 0.5, 0.5, 50.0), 255); // far and behind
    assert_eq!(priority(&EYE, &[0.0, 0.0, -50.0], 0.5, 0.5, 50.0), 128); // at D_max ahead: ΔP = 0.5
    assert_eq!(priority(&EYE, &[25.0, 0.0, 0.0], 0.5, 0.5, 50.0), 191); // half D_max, 90° off: ΔP = 0.25
  }
}
