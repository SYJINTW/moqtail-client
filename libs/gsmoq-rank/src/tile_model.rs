//! Tile quality model on the client (`client-ranked --tile-model online`): q̂_k for every tile from the client's own
//! pose, as `data/client_tile_model.py` computes it offline.
//!
//! Inputs (all on the client): the pose, the catalog (tile centroids, per-track tile weight, axis directions) and
//! `<dataset>/tile_model_online.json` from `data/export_tile_model.py` (LightGBM text dump, tile boxes and counts,
//! per-tile statistics). Features: v_k (edge/visibility.py tiles_in_view), cos_cam_tile, f_lNs, f_ld, f_s0-2, f_lWs,
//! f_lWN + per-tile statistics; q̂ = exp(model) on tiles in view with tile weight > 0, else 0 (`quality` with `view_test` false: on every tile with weight > 0).
//! A spec with `view_test` false (a model fitted on every tile, optionally with the `MARGINS` inputs): no box test anywhere, the request
//! plan and the buffer's score are q̂ on every tile with weight > 0.
//! Tile weight = catalog `weight_key` of the track taken (the order nearest to the tile -> camera direction).
//! float32 where the Python side computes in float32.

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::collections::HashMap;

/// One LightGBM regression model from its text dump (`booster.model_to_string()`): sum of the trees' leaf values
/// (the first tree holds the boost-from-average init score; shrinkage is already in the leaf values).
pub struct Gbdt {
  trees: Vec<Tree>,
  n_features: usize,
}

struct Tree {
  split_feature: Vec<usize>,
  threshold: Vec<f64>,
  decision_type: Vec<u8>,
  left: Vec<i32>,
  right: Vec<i32>,
  leaf_value: Vec<f64>,
}

impl Tree {
  fn predict(&self, x: &[f32]) -> f64 {
    if self.split_feature.is_empty() {
      return self.leaf_value[0];
    }
    let mut node = 0i32;
    while node >= 0 {
      let n = node as usize;
      let mut f = x[self.split_feature[n]] as f64;
      let dt = self.decision_type[n];
      let missing = (dt >> 2) & 3; // 0 none, 1 zero, 2 NaN (LightGBM NumericalDecision)
      if f.is_nan() && missing != 2 {
        f = 0.0;
      }
      let go_default = (missing == 1 && (-1e-35..=1e-35).contains(&f)) || (missing == 2 && f.is_nan());
      let left = if go_default { dt & 2 != 0 } else { f <= self.threshold[n] };
      node = if left { self.left[n] } else { self.right[n] };
    }
    self.leaf_value[!node as usize]
  }
}

impl Gbdt {
  pub fn parse(text: &str) -> Result<Self> {
    let mut trees = Vec::new();
    let mut n_features = 0;
    let mut cur: Option<HashMap<&str, &str>> = None;
    let finish = |m: HashMap<&str, &str>| -> Result<Tree> {
      fn nums<T: std::str::FromStr>(m: &HashMap<&str, &str>, k: &str) -> Result<Vec<T>> {
        m.get(k).map_or(Ok(vec![]), |s| {
          s.split_whitespace().map(|v| v.parse::<T>().map_err(|_| anyhow::anyhow!("LightGBM {k}: {v}"))).collect()
        })
      }
      if m.get("num_cat").is_some_and(|v| *v != "0") || m.get("is_linear").is_some_and(|v| *v != "0") {
        bail!("LightGBM: categorical splits or linear trees not supported");
      }
      let t = Tree {
        split_feature: nums(&m, "split_feature")?,
        threshold: nums(&m, "threshold")?,
        decision_type: nums(&m, "decision_type")?,
        left: nums(&m, "left_child")?,
        right: nums(&m, "right_child")?,
        leaf_value: nums(&m, "leaf_value")?,
      };
      if t.decision_type.iter().any(|d| d & 1 != 0) {
        bail!("LightGBM: categorical split");
      }
      Ok(t)
    };
    for line in text.lines() {
      let line = line.trim();
      if line.starts_with("Tree=") {
        if let Some(m) = cur.take() {
          trees.push(finish(m)?);
        }
        cur = Some(HashMap::new());
      } else if line == "end of trees" {
        if let Some(m) = cur.take() {
          trees.push(finish(m)?);
        }
        break;
      } else if let Some((k, v)) = line.split_once('=') {
        match &mut cur {
          Some(m) => {
            m.insert(k, v);
          }
          None => match k {
            "max_feature_idx" => n_features = v.parse::<usize>()? + 1,
            "objective" if !v.starts_with("regression") => bail!("LightGBM objective {v}: only regression (no output transform)"),
            "num_tree_per_iteration" | "num_class" if v != "1" => bail!("LightGBM {k}={v}: one output only"),
            "average_output" => bail!("LightGBM average_output (random forest) not supported"),
            _ => {}
          },
        }
      }
    }
    if trees.is_empty() {
      bail!("LightGBM: no trees");
    }
    Ok(Gbdt { trees, n_features })
  }

  pub fn predict(&self, x: &[f32]) -> f64 {
    debug_assert_eq!(x.len(), self.n_features);
    self.trees.iter().map(|t| t.predict(x)).sum()
  }
}

#[derive(Deserialize)]
struct Spec {
  kind: String,
  cols: Vec<String>,
  model_txt: String,
  weight_key: String,
  tile_min: Vec<[f64; 3]>,
  tile_max: Vec<[f64; 3]>,
  tile_n: Vec<f64>,
  width: u32,
  height: u32,
  /// the boxes the model was trained on, "cell" or "extent"; absent: not checked (the spec's file name, tile_model_online.json
  /// or tile_model_online_extent.json, then says it)
  #[serde(default)]
  visibility_box: Option<String>,
  /// false: the model was fitted on every tile with weight > 0 and takes no box test (data/train_tile_model.py
  /// --view-test-variants): the request plan and the buffer's score are its q̂ on every such tile. Absent: true.
  #[serde(default = "yes")]
  view_test: bool,
}

fn yes() -> bool {
  true
}

/// The trace as the Python side reads it (float64). The browser has no trace: `camera_angle_x` only, no frames (`plan_at`).
#[derive(Deserialize)]
pub struct Trace {
  pub camera_angle_x: f64,
  pub frames: Vec<TraceFrame>,
}

#[derive(Deserialize)]
pub struct TraceFrame {
  pub transform_matrix: [[f64; 4]; 4],
}

/// Camera as edge/scheduler.py Scene.camera builds it (float32 world-view transform, row-vector convention:
/// p_view = [p, 1] · wv; camera looks along +z).
struct Cam {
  wv: [[f32; 4]; 4],
  center: [f32; 3],
  fov_x: f64,
  fov_y: f64,
}

fn inv4(m: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
  // Gauss-Jordan with partial pivoting
  let mut a = *m;
  let mut b = [[0.0; 4]; 4];
  for (i, r) in b.iter_mut().enumerate() {
    r[i] = 1.0;
  }
  for c in 0..4 {
    let p = (c..4).max_by(|&i, &j| a[i][c].abs().partial_cmp(&a[j][c].abs()).unwrap()).unwrap();
    a.swap(c, p);
    b.swap(c, p);
    let d = a[c][c];
    for j in 0..4 {
      a[c][j] /= d;
      b[c][j] /= d;
    }
    for i in 0..4 {
      if i != c {
        let f = a[i][c];
        for j in 0..4 {
          a[i][j] -= f * a[c][j];
          b[i][j] -= f * b[c][j];
        }
      }
    }
  }
  b
}

impl Cam {
  fn new(c2w_nerf: &[[f64; 4]; 4], fov_x: f64, w: u32, h: u32) -> Self {
    // the Python side passes the pose as float32
    let mut c2w = [[0.0f64; 4]; 4];
    for i in 0..4 {
      for j in 0..4 {
        c2w[i][j] = c2w_nerf[i][j] as f32 as f64;
      }
    }
    for r in c2w.iter_mut().take(3) {
      r[1] = -r[1];
      r[2] = -r[2];
    }
    let w2c = inv4(&c2w);
    let mut wv = [[0.0f32; 4]; 4];
    for i in 0..4 {
      for j in 0..4 {
        wv[i][j] = w2c[j][i] as f32;
      }
    }
    let mut wv64 = [[0.0f64; 4]; 4];
    for i in 0..4 {
      for j in 0..4 {
        wv64[i][j] = wv[i][j] as f64;
      }
    }
    let iv = inv4(&wv64);
    let center = [iv[3][0] as f32, iv[3][1] as f32, iv[3][2] as f32];
    let focal = w as f64 / (2.0 * (fov_x / 2.0).tan()); // fov2focal, then focal2fov for the height
    let fov_y = 2.0 * (h as f64 / (2.0 * focal)).atan();
    Cam { wv, center, fov_x, fov_y }
  }

  fn view(&self, p: [f32; 3]) -> [f32; 3] {
    let w = &self.wv;
    let mut o = [0.0f32; 3];
    for (j, v) in o.iter_mut().enumerate() {
      *v = p[0] * w[0][j] + p[1] * w[1][j] + p[2] * w[2][j] + w[3][j];
    }
    o
  }
}

/// `box_in_view` of each box (edge/visibility.py tiles_in_view).
fn boxes_in_view(mn: &[[f32; 3]], mx: &[[f32; 3]], cam: &Cam) -> Vec<bool> {
  let (tx, ty) = ((0.5 * cam.fov_x).tan() as f32, (0.5 * cam.fov_y).tan() as f32);
  (0..mn.len()).map(|k| box_in_view(&box_corners(mn[k], mx[k]).map(|c| cam.view(c)), tx, ty)).collect()
}

/// The 8 corners of the box `a`..`b`.
pub fn box_corners(a: [f32; 3], b: [f32; 3]) -> [[f32; 3]; 8] {
  std::array::from_fn(|i| [if i & 4 != 0 { b[0] } else { a[0] }, if i & 2 != 0 { b[1] } else { a[1] }, if i & 1 != 0 { b[2] } else { a[2] }])
}

/// Separating-plane test of a box given by its 8 corners in camera space (z > 0 in front, half-FOV tangents `tx`,
/// `ty`): out of view only if all corners lie outside one side (near 0.01, left, right, top, bottom); no far plane.
/// Never misses a box in view; a box just outside a corner of the view can count as visible.
pub fn box_in_view(corners: &[[f32; 3]; 8], tx: f32, ty: f32) -> bool {
  let mut all = [true; 5];
  for &[x, y, z] in corners {
    let side = [z < 0.01, x > z * tx, -x > z * tx, y > z * ty, -y > z * ty];
    for s in 0..5 {
      all[s] &= side[s];
    }
  }
  !all.iter().any(|&o| o)
}

/// Model inputs of a model fitted without the box test (edge/visibility.py view_margins): per side of the view (right, left,
/// bottom, top, front) the largest angle, over the box's 8 corners in camera space, between the direction to the corner and that
/// side's plane, in degrees, positive inside. All five positive is `box_in_view` (but for its near distance).
pub const MARGINS: [&str; 5] = ["m_right", "m_left", "m_bottom", "m_top", "m_front"];

pub fn view_margins(corners: &[[f32; 3]; 8], half_fov_x: f64, half_fov_y: f64) -> [f32; 5] {
  let (sx, cx, sy, cy) = (half_fov_x.sin() as f32, half_fov_x.cos() as f32, half_fov_y.sin() as f32, half_fov_y.cos() as f32);
  let mut m = [f32::NEG_INFINITY; 5];
  for &[x, y, z] in corners {
    let r = (x * x + y * y + z * z).sqrt().max(1e-12);
    for (s, v) in [z * sx - x * cx, z * sx + x * cx, z * sy - y * cy, z * sy + y * cy, z].into_iter().enumerate() {
      m[s] = m[s].max(v / r);
    }
  }
  m.map(|v| v.clamp(-1.0, 1.0).asin().to_degrees())
}

/// The tiles' centres, from their boxes.
pub fn tile_centres(mn: &[[f32; 3]], mx: &[[f32; 3]]) -> Vec<[f32; 3]> {
  mn.iter().zip(mx).map(|(a, b)| [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, (a[2] + b[2]) / 2.0]).collect()
}

/// Tiles (boxes `mn`..`mx`) in view at a NeRF camera-to-world pose (`camera_angle_x` = fov_x, image `w` x `h`).
/// Also the client buffer's and the `--delivery weight` gate's and the whole-tile request's visibility test, and V of `VisibilityDistance` (buffer.rs, whole_tile.rs, policy/client_ranked.rs).
pub fn tiles_in_view(mn: &[[f32; 3]], mx: &[[f32; 3]], c2w: &[[f64; 4]; 4], fov_x: f64, w: u32, h: u32) -> Vec<bool> {
  boxes_in_view(mn, mx, &Cam::new(c2w, fov_x, w, h))
}

pub struct TileModel {
  spec: Spec,
  stat: HashMap<String, Vec<f64>>,
  gbdt: Gbdt,
  mn: Vec<[f32; 3]>,
  mx: Vec<[f32; 3]>,
  centre: Vec<[f32; 3]>,
  trace: Trace,
  centroid: Vec<[f64; 3]>,
  track_weight: Vec<f64>,
  n_layers: usize,
  axes: Vec<[f64; 3]>,
}

/// How the client buffer's quality policy scores a track (`--buffer-quality-score`): q̂ of its tile as the maximum or the
/// mean over the five poses (the current and four predicted), times the share of the track's energy the client holds or not.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "clap", derive(clap::ValueEnum))]
pub enum QualityScore {
  /// max over the poses
  #[cfg_attr(feature = "clap", value(name = "max"))]
  Max,
  /// mean over the poses
  #[cfg_attr(feature = "clap", value(name = "mean"))]
  Mean,
  /// max over the poses x E_held / E
  #[cfg_attr(feature = "clap", value(name = "max-held"))]
  MaxHeld,
  /// mean over the poses x E_held / E
  #[cfg_attr(feature = "clap", value(name = "mean-held"))]
  MeanHeld,
}

impl QualityScore {
  /// q̂ over the poses as their mean (else their maximum).
  pub fn is_mean(self) -> bool {
    matches!(self, QualityScore::Mean | QualityScore::MeanHeld)
  }

  /// Times the share of the track's energy held.
  pub fn held(self) -> bool {
    matches!(self, QualityScore::MaxHeld | QualityScore::MeanHeld)
  }
}

/// q̂_k, MoQ priority from its rank and the order to take, per tile, for one pose.
pub struct Plan {
  pub q: Vec<f64>,
  pub prio: Vec<u8>,
  pub dir: Vec<usize>,
}

impl TileModel {
  /// Reads the files and builds the model with `new`. spec: `<dataset>/tile_model_online.json`; cat: the dataset's catalog.json,
  /// parsed; trace: the camera path.
  #[cfg(not(target_arch = "wasm32"))]
  pub fn load(spec_path: &str, cat: &serde_json::Value, trace_path: &str, vb: VisBox) -> Result<Self> {
    let raw: serde_json::Value = serde_json::from_reader(std::io::BufReader::new(
      std::fs::File::open(spec_path).with_context(|| format!("{spec_path} (GS-MOQT data/export_tile_model.py)"))?,
    ))?;
    let model_txt = raw["model_txt"].as_str().context("tile model spec model_txt")?;
    let model_txt = std::fs::read_to_string(model_txt).with_context(|| model_txt.to_string())?;
    let trace: Trace = serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(trace_path)?))?;
    Self::new(raw, &model_txt, cat, trace, vb).with_context(|| spec_path.to_string())
  }

  /// spec: `<dataset>/tile_model_online.json`, parsed; model_txt: the LightGBM text file its `model_txt` names; cat: the dataset's
  /// catalog.json, parsed.
  pub fn new(raw: serde_json::Value, model_txt: &str, cat: &serde_json::Value, trace: Trace, vb: VisBox) -> Result<Self> {
    let stat: HashMap<String, Vec<f64>> = serde_json::from_value(raw["static"].clone())?;
    let spec: Spec = serde_json::from_value(raw)?;
    if spec.kind != "client" {
      bail!("tile model kind {} (only the scale-free client model)", spec.kind);
    }
    if let Some(b) = spec.visibility_box.as_deref() {
      if VisBox::parse(b)? != vb {
        bail!("tile model trained on {b} boxes, the in-view test uses {} boxes", vb.name());
      }
    }
    let gbdt = Gbdt::parse(model_txt)?;
    if gbdt.n_features != spec.cols.len() {
      bail!("{}: {} model inputs, spec lists {}", spec.model_txt, gbdt.n_features, spec.cols.len());
    }
    let centroid: Vec<[f64; 3]> =
      cat["groups"].as_array().context("catalog groups")?.iter().map(|g| serde_json::from_value(g["centroid"].clone())).collect::<Result<_, _>>()?;
    let n_layers = cat["n_layers"].as_u64().context("catalog n_layers")? as usize;
    let key = &spec.weight_key;
    let track_weight: Vec<f64> = serde_json::from_value(cat[key].clone()).with_context(|| format!("catalog {key}"))?;
    let mut axes = vec![];
    if n_layers > 1 {
      if cat["directions"].as_str() != Some("axis") || n_layers != 6 {
        bail!("online tile model: view-independent or 6 axis directions only");
      }
      let up: [f64; 3] = serde_json::from_value(cat["up"].clone())?;
      let b: [[f64; 3]; 2] = serde_json::from_value(cat["azimuth_basis"].clone())?;
      let neg = |v: [f64; 3]| [-v[0], -v[1], -v[2]];
      axes = vec![b[0], neg(b[0]), b[1], neg(b[1]), up, neg(up)];
    }
    let f32x3 = |v: &[f64; 3]| [v[0] as f32, v[1] as f32, v[2] as f32];
    let mn: Vec<[f32; 3]> = spec.tile_min.iter().map(f32x3).collect();
    let mx: Vec<[f32; 3]> = spec.tile_max.iter().map(f32x3).collect();
    let centre = tile_centres(&mn, &mx);
    let (mn, mx) = if vb == VisBox::Cell { (mn, mx) } else { view_boxes(cat, vb)? };  // the in-view test's boxes
    if centroid.len() != mn.len() || track_weight.len() != mn.len() * n_layers {
      bail!("catalog has {} tiles / {} track weights, tile model {} tiles", centroid.len(), track_weight.len(), mn.len());
    }
    for j in 0..3 {
      if !stat.contains_key(&format!("scale_{j}_mean")) {
        bail!("static column scale_{j}_mean missing (f_s{j})");
      }
    }
    for c in &spec.cols {
      let per_pose =
        matches!(c.as_str(), "v_k" | "cos_cam_tile" | "f_lNs" | "f_ld" | "f_s0" | "f_s1" | "f_s2" | "f_lWs" | "f_lWN") || MARGINS.contains(&c.as_str());
      if !per_pose && !stat.contains_key(c) {
        bail!("tile model input {c}: neither computed nor in the spec's static columns");
      }
    }
    Ok(TileModel { spec, stat, gbdt, mn, mx, centre, trace, centroid, track_weight, n_layers, axes })
  }

  /// `box_in_view` of each tile's in-view box.
  fn in_view(&self, cam: &Cam) -> Vec<bool> {
    boxes_in_view(&self.mn, &self.mx, cam)
  }

  pub fn n_tiles(&self) -> usize {
    self.mn.len()
  }

  /// q̂ per tile over the poses, their mean or their largest as `score` says (the buffer's valuation of a tile). `view_test` false:
  /// q̂ of every tile with weight > 0, as the model predicts it at that pose, not 0 outside the view (`q_client`); a model fitted
  /// without the box test never takes it.
  pub fn quality(&self, poses: &[predictors::viewport::C2w], score: QualityScore, view_test: bool) -> Vec<f64> {
    let view_test = view_test && self.spec.view_test;
    let per_pose: Vec<Vec<f64>> = poses.iter().map(|p| self.plan_with(&p.map(|r| r.map(|v| v as f64)), view_test).q).collect();
    over_poses(&per_pose, self.n_tiles(), score.is_mean())
  }

  /// The tile plan at trace frame `f` (clamped to the trace).
  pub fn plan(&self, f: usize) -> Plan {
    self.plan_at(&self.trace.frames[f.min(self.trace.frames.len() - 1)].transform_matrix)
  }

  /// The tile plan at camera-to-world pose `fr` (trace row order).
  pub fn plan_at(&self, fr: &[[f64; 4]; 4]) -> Plan {
    self.plan_with(fr, self.spec.view_test)
  }

  fn plan_with(&self, fr: &[[f64; 4]; 4], view_test: bool) -> Plan {
    let nt = self.mn.len();
    let pos = [fr[0][3], fr[1][3], fr[2][3]];
    let dir: Vec<usize> = (0..nt)
      .map(|g| {
        if self.n_layers == 1 {
          return 0;
        }
        let c = self.centroid[g];
        let v = [pos[0] - c[0], pos[1] - c[1], pos[2] - c[2]]; // tile -> camera
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-9);
        let mut best = (0, f64::NEG_INFINITY);
        for (l, a) in self.axes.iter().enumerate() {
          let d = (v[0] * a[0] + v[1] * a[1] + v[2] * a[2]) / n;
          if d > best.1 {
            best = (l, d);
          }
        }
        best.0
      })
      .collect();
    let cam = Cam::new(fr, self.trace.camera_angle_x, self.spec.width, self.spec.height);
    let w: Vec<f64> = (0..nt).map(|g| self.track_weight[g * self.n_layers + dir[g]]).collect();
    let q = self.q_client(&cam, &w, view_test);
    // rank 0 = highest q̂
    let mut order: Vec<usize> = (0..nt).collect();
    order.sort_by(|&a, &b| q[b].partial_cmp(&q[a]).unwrap_or(std::cmp::Ordering::Equal));
    let prio = priority_of_rank(&order);
    Plan { q, prio, dir }
  }

  fn predict(&self, f: &HashMap<&str, f32>, k: usize) -> f64 {
    let x: Vec<f32> = self.spec.cols.iter().map(|c| f.get(c.as_str()).copied().unwrap_or_else(|| self.stat[c][k] as f32)).collect();
    self.gbdt.predict(&x)
  }

  /// `view_test` false: the tiles predicted are all with w > 0, and the normalisers run over them, not over the in-view ones.
  fn q_client(&self, cam: &Cam, w: &[f64], view_test: bool) -> Vec<f64> {
    let nt = self.mn.len();
    let v = self.in_view(cam);
    let pos = [cam.center[0] as f64, cam.center[1] as f64, cam.center[2] as f64];
    let f3 = [cam.wv[0][2] as f64, cam.wv[1][2] as f64, cam.wv[2][2] as f64];
    let fnorm = (f3[0] * f3[0] + f3[1] * f3[1] + f3[2] * f3[2]).sqrt();
    let mut dist = vec![0.0; nt];
    let mut cos = vec![0.0; nt];
    for k in 0..nt {
      let t = self.centre[k];
      let to = [t[0] as f64 - pos[0], t[1] as f64 - pos[1], t[2] as f64 - pos[2]];
      dist[k] = (to[0] * to[0] + to[1] * to[1] + to[2] * to[2]).sqrt();
      let d = dist[k].max(1e-12);
      cos[k] = (0..3).map(|j| to[j] / d * (f3[j] / fnorm)).sum();
    }
    let m: Vec<usize> = (0..nt).filter(|&k| (v[k] || !view_test) && w[k] > 0.0).collect();
    let mut q = vec![0.0; nt];
    if m.is_empty() {
      return q;
    }
    let n = &self.spec.tile_n;
    let mean = |x: &dyn Fn(usize) -> f64| m.iter().map(|&k| x(k)).sum::<f64>() / m.len() as f64;
    let n_sum: f64 = m.iter().map(|&k| n[k]).sum();
    let w_sum: f64 = m.iter().map(|&k| w[k]).sum();
    let mut dm: Vec<f64> = m.iter().map(|&k| dist[k]).collect();
    dm.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = if dm.len() % 2 == 1 { dm[dm.len() / 2] } else { (dm[dm.len() / 2 - 1] + dm[dm.len() / 2]) / 2.0 };
    let s: Vec<&Vec<f64>> = (0..3).map(|j| &self.stat[&format!("scale_{j}_mean")]).collect();
    let s_mean: Vec<f64> = (0..3).map(|j| mean(&|k| s[j][k])).collect();
    let wn = |k: usize| (w[k] / n[k].max(1.0)).ln();
    let wn_mean = mean(&wn);
    let margins = self.spec.cols.iter().any(|c| MARGINS.contains(&c.as_str()));
    for &k in &m {
      let mut f: HashMap<&str, f32> = [
        ("v_k", 1.0f32),
        ("cos_cam_tile", cos[k] as f32),
        ("f_lNs", (n[k].max(1.0) / n_sum).ln() as f32),
        ("f_ld", (dist[k].max(1e-9) / med).ln() as f32),
        ("f_s0", (s[0][k] - s_mean[0]) as f32),
        ("f_s1", (s[1][k] - s_mean[1]) as f32),
        ("f_s2", (s[2][k] - s_mean[2]) as f32),
        ("f_lWs", (w[k] / w_sum).ln() as f32),
        ("f_lWN", (wn(k) - wn_mean) as f32),
      ]
      .into_iter()
      .collect();
      if margins {
        f.extend(MARGINS.into_iter().zip(view_margins(&box_corners(self.mn[k], self.mx[k]).map(|c| cam.view(c)), 0.5 * cam.fov_x, 0.5 * cam.fov_y)));
      }
      q[k] = self.predict(&f, k).exp();
    }
    q
  }
}

/// Floor of the distance, as the selector's `Scene.vd_score` (the camera inside a tile centre).
const MIN_DISTANCE: f32 = 1e-3;

/// Tile-based baseline ranking (`--tile-model visibility-distance`): LTS's score and order (Sun et al. 2025 §4.1) as the selector's
/// `Scene.vd_score`: score = V_k / d_k^2; V_k = 1 iff the tile's box overlaps the view (our visibility test, the tile quality model's
/// v_k, the buffer's and the whole-tile request's), else 0; d_k = distance from the camera to the tile centre; no per-byte term.
/// Tiles by score, nearest first within a score, so the out-of-view tiles (score 0) follow nearest first. Reads only the dataset's
/// catalog.json. float32 where the Python side computes in float32.
pub struct VisibilityDistance {
  mn: Vec<[f32; 3]>,
  mx: Vec<[f32; 3]>,
  centre: Vec<[f32; 3]>,
  /// image size of the in-view test: the client's --width x --height
  width: u32,
  height: u32,
}

/// Which box the tile-in-view test uses (`--visibility-box`, config `visibility.box`). The tile centres (distances) are the
/// cell's either way.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "clap", derive(clap::ValueEnum))]
pub enum VisBox {
  /// the tiling cell (`tile_min_corners`, `tile_max_corners`)
  #[cfg_attr(feature = "clap", value(name = "cell"))]
  Cell,
  /// the union of the tile's primitives' own boxes, centre +- the renderer's cutoff (`tile_min_extent`, `tile_max_extent`,
  /// GS-MOQT data/tile_extent_boxes.py): a tile whose primitives reach the view counts as in view
  #[cfg_attr(feature = "clap", value(name = "extent"))]
  Extent,
}

impl VisBox {
  /// From its name, as config `visibility.box`, a tile model spec's `visibility_box` and the web page's `box` say it.
  pub fn parse(name: &str) -> Result<Self> {
    match name {
      "cell" => Ok(VisBox::Cell),
      "extent" => Ok(VisBox::Extent),
      x => bail!("visibility box {x}: only cell and extent"),
    }
  }

  pub fn name(self) -> &'static str {
    match self {
      VisBox::Cell => "cell",
      VisBox::Extent => "extent",
    }
  }
}

/// The tiles' boxes (`tile_min_corners`, `tile_max_corners`) of a dataset catalog.
pub fn tile_boxes(cat: &serde_json::Value) -> Result<(Vec<[f32; 3]>, Vec<[f32; 3]>)> {
  boxes_of(cat, "tile_min_corners", "tile_max_corners")
}

/// The boxes of the tile-in-view test: the cells, or the extent boxes.
pub fn view_boxes(cat: &serde_json::Value, vb: VisBox) -> Result<(Vec<[f32; 3]>, Vec<[f32; 3]>)> {
  match vb {
    VisBox::Cell => tile_boxes(cat),
    VisBox::Extent => {
      let (n, b) = (tile_boxes(cat)?.0.len(), boxes_of(cat, "tile_min_extent", "tile_max_extent")?);
      if b.0.len() != n {
        bail!("catalog: {} extent boxes for {n} tiles", b.0.len());
      }
      Ok(b)
    }
  }
}

fn boxes_of(cat: &serde_json::Value, lo: &str, hi: &str) -> Result<(Vec<[f32; 3]>, Vec<[f32; 3]>)> {
  let boxes = |k: &str| -> Result<Vec<[f32; 3]>> {
    let v: Vec<[f64; 3]> = serde_json::from_value(cat[k].clone()).with_context(|| format!("catalog {k}"))?;
    Ok(v.iter().map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect())
  };
  let (mn, mx) = (boxes(lo)?, boxes(hi)?);
  if mx.len() != mn.len() {
    bail!("catalog: tile boxes differ in length");
  }
  Ok((mn, mx))
}

impl VisibilityDistance {
  pub fn from_catalog(cat: &serde_json::Value, width: u32, height: u32, vb: VisBox) -> Result<Self> {
    let (cmn, cmx) = tile_boxes(cat)?;
    let centre = tile_centres(&cmn, &cmx);
    let (mn, mx) = view_boxes(cat, vb)?;
    Ok(Self { mn, mx, centre, width, height })
  }

  /// The plan at camera-to-world pose `fr`; `q` = the score V_k / d_k^2, one order per tile.
  pub fn plan_at(&self, fr: &[[f64; 4]; 4], fov_x: f64) -> Plan {
    let (score, order) = self.rank(fr, fov_x);
    Plan { q: score.iter().map(|&s| s as f64).collect(), prio: priority_of_rank(&order), dir: vec![0; order.len()] }
  }

  /// Score per tile and the tiles in send order.
  fn rank(&self, fr: &[[f64; 4]; 4], fov_x: f64) -> (Vec<f32>, Vec<usize>) {
    let cam = Cam::new(fr, fov_x, self.width, self.height);
    let seen = boxes_in_view(&self.mn, &self.mx, &cam);
    let dist: Vec<f32> = self
      .centre
      .iter()
      .map(|t| ((t[0] - cam.center[0]).powi(2) + (t[1] - cam.center[1]).powi(2) + (t[2] - cam.center[2]).powi(2)).sqrt())
      .collect();
    let score: Vec<f32> = (0..dist.len()).map(|k| if seen[k] { 1.0 / dist[k].max(MIN_DISTANCE).powi(2) } else { 0.0 }).collect();
    let mut order: Vec<usize> = (0..dist.len()).collect();
    order.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(dist[a].total_cmp(&dist[b])));
    (score, order)
  }
}

/// Per tile, the mean or the largest of its values over the poses (0 without poses).
fn over_poses(per_pose: &[Vec<f64>], n_tiles: usize, mean: bool) -> Vec<f64> {
  (0..n_tiles)
    .map(|k| {
      let v = per_pose.iter().map(|q| q[k]);
      if mean { v.sum::<f64>() / per_pose.len().max(1) as f64 } else { v.fold(0.0, f64::max) }
    })
    .collect()
}

/// MoQ priority per tile from the tiles in rank order (best first): round-half-even(255 · rank / (T − 1)), as numpy rounds.
fn priority_of_rank(order: &[usize]) -> Vec<u8> {
  let mut prio = vec![0u8; order.len()];
  let m = (order.len().max(2) - 1) as f64;
  for (r, &g) in order.iter().enumerate() {
    prio[g] = round_half_even(255.0 * r as f64 / m) as u8;
  }
  prio
}

fn round_half_even(x: f64) -> f64 {
  let r = x.round();
  if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 { r - x.signum() } else { r }
}

#[cfg(test)]
mod tests {
  use super::{Gbdt, QualityScore, TileModel, VisibilityDistance, box_corners, box_in_view, round_half_even, view_margins};
  use std::io::Write;

  /// Dump every trace frame's plan in the q_hat.csv format, to compare with the Python q̂:
  /// TILE_MODEL_DUMP=<spec>,<catalog>,<trace>,<out.csv> cargo test -p gsmoq-rank dump_plans -- --ignored
  #[test]
  #[ignore]
  fn dump_plans() {
    let a: Vec<String> = std::env::var("TILE_MODEL_DUMP").unwrap().split(',').map(String::from).collect();
    let cat: serde_json::Value = serde_json::from_reader(std::fs::File::open(&a[1]).unwrap()).unwrap();
    let m = TileModel::load(&a[0], &cat, &a[2], super::VisBox::Cell).unwrap();
    let mut w = std::io::BufWriter::new(std::fs::File::create(&a[3]).unwrap());
    writeln!(w, "t_s,frame,tile,q_hat,prio,dir").unwrap();
    for f in 0..m.trace.frames.len() {
      let p = m.plan(f);
      for g in 0..p.q.len() {
        writeln!(w, "0,{},{},{:e},{},{}", f, g, p.q[g], p.prio[g], p.dir[g]).unwrap();
      }
    }
  }

  /// testdata/vd_ranking_small_city.json: the selector's vd_lod_tile_order at six poses (data/export_vd_ranking_fixture.py).
  #[test]
  fn visibility_distance_order_equals_the_selectors() {
    let fx: serde_json::Value = serde_json::from_str(include_str!("../testdata/vd_ranking_small_city.json")).unwrap();
    let vd = VisibilityDistance::from_catalog(&fx["catalog"], 1600, 1600, super::VisBox::Cell).unwrap();
    let fov = fx["fov_x"].as_f64().unwrap();
    for (pose, want) in fx["poses"].as_array().unwrap().iter().zip(fx["orders"].as_array().unwrap()) {
      let pose: [[f64; 4]; 4] = serde_json::from_value(pose.clone()).unwrap();
      let want: Vec<usize> = serde_json::from_value(want.clone()).unwrap();
      assert_eq!(vd.rank(&pose, fov).1, want);
    }
  }

  /// LTS score: 1 / d^2 for tiles in view, 0 for the rest, in score order, no per-byte or 0.01 term.
  #[test]
  fn visibility_distance_score_is_one_over_distance_squared_in_view_only() {
    let fx: serde_json::Value = serde_json::from_str(include_str!("../testdata/vd_ranking_small_city.json")).unwrap();
    let vd = VisibilityDistance::from_catalog(&fx["catalog"], 1600, 1600, super::VisBox::Cell).unwrap();
    let fov = fx["fov_x"].as_f64().unwrap();
    let mut mixed = false;
    for pose in fx["poses"].as_array().unwrap() {
      let pose: [[f64; 4]; 4] = serde_json::from_value(pose.clone()).unwrap();
      let (score, order) = vd.rank(&pose, fov);
      let cam = super::Cam::new(&pose, fov, 1600, 1600);
      let seen = super::boxes_in_view(&vd.mn, &vd.mx, &cam);
      for k in 0..score.len() {
        let d2: f32 = (0..3).map(|i| (vd.centre[k][i] - cam.center[i]).powi(2)).sum();
        let want = if seen[k] { 1.0 / d2 } else { 0.0 };
        assert!((score[k] - want).abs() <= 1e-5 * want, "tile {k}: {} vs {want}", score[k]);
      }
      assert!(order.windows(2).all(|w| score[w[0]] >= score[w[1]]));
      mixed |= seen.iter().any(|&s| s) && seen.iter().any(|&s| !s);
    }
    assert!(mixed, "fixture has a pose with tiles both in and out of view");
  }

  #[test]
  fn quality_over_poses_is_the_mean_or_the_largest() {
    let q = [vec![1.0, 4.0], vec![3.0, 0.0], vec![2.0, 2.0]];
    assert_eq!(super::over_poses(&q, 2, false), vec![3.0, 4.0]);
    assert_eq!(super::over_poses(&q, 2, true), vec![2.0, 2.0]);
    assert_eq!(super::over_poses(&[], 2, true), vec![0.0, 0.0]);
  }

  #[test]
  fn numpy_rounding() {
    assert_eq!(round_half_even(0.5), 0.0);
    assert_eq!(round_half_even(1.5), 2.0);
    assert_eq!(round_half_even(2.5), 2.0);
    assert_eq!(round_half_even(2.4), 2.0);
    assert_eq!(round_half_even(254.6), 255.0);
  }

  #[test]
  fn tree_walk_and_missing() {
    // stump on feature 0 at 1.5 (default left, missing type NaN = decision_type 2 | 8 = 10) + a one-leaf tree
    let txt = "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nmax_feature_idx=1\nobjective=regression\n\n\
      Tree=0\nnum_leaves=2\nnum_cat=0\nsplit_feature=0\nthreshold=1.5\ndecision_type=10\nleft_child=-1\nright_child=-2\n\
      leaf_value=1 2\nshrinkage=1\n\nTree=1\nnum_leaves=1\nnum_cat=0\nleaf_value=0.25\nshrinkage=1\n\nend of trees\n";
    let g = Gbdt::parse(txt).unwrap();
    assert_eq!(g.predict(&[1.0, 0.0]), 1.25);
    assert_eq!(g.predict(&[1.5, 0.0]), 1.25); // <= threshold goes left
    assert_eq!(g.predict(&[2.0, 0.0]), 2.25);
    assert_eq!(g.predict(&[f32::NAN, 0.0]), 1.25); // NaN, missing type NaN, default left
  }

  /// Two tiles, one in view and far, one behind the camera and near, and a model that rates near tiles higher (stump on f_ld).
  fn two_tile_model() -> TileModel {
    let stump = "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nmax_feature_idx=0\nobjective=regression\n\n\
      Tree=0\nnum_leaves=2\nnum_cat=0\nsplit_feature=0\nthreshold=0\ndecision_type=2\nleft_child=-1\nright_child=-2\n\
      leaf_value=2 0\nshrinkage=1\n\nend of trees\n";
    let spec: super::Spec = serde_json::from_value(serde_json::json!({
      "kind": "client", "cols": ["f_ld"], "model_txt": "", "weight_key": "w",
      "tile_min": [[-1.0, -1.0, -11.0], [-0.5, -0.5, 1.5]], "tile_max": [[1.0, 1.0, -9.0], [0.5, 0.5, 2.5]],
      "tile_n": [100.0, 100.0], "width": 64, "height": 64,
    }))
    .unwrap();
    let (mn, mx) = (spec.tile_min.iter().map(|v| v.map(|x| x as f32)).collect::<Vec<_>>(), spec.tile_max.iter().map(|v| v.map(|x| x as f32)).collect::<Vec<_>>());
    let stat = (0..3).map(|j| (format!("scale_{j}_mean"), vec![0.1, 0.1])).collect();
    let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    TileModel {
      centre: super::tile_centres(&mn, &mx), mn, mx, spec, stat, gbdt: Gbdt::parse(stump).unwrap(),
      trace: super::Trace { camera_angle_x: 1.0, frames: vec![super::TraceFrame { transform_matrix: identity }] },
      centroid: vec![[0.0; 3]; 2], track_weight: vec![1.0, 1.0], n_layers: 1, axes: vec![],
    }
  }

  #[test]
  fn model_fitted_without_the_view_test_plans_and_scores_tiles_out_of_view() {
    let mut m = two_tile_model();
    m.spec.view_test = false;
    let pose = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    let plan = m.plan_at(&m.trace.frames[0].transform_matrix);
    assert!(plan.q[1] > plan.q[0] && plan.q[0] > 0.0, "{:?}", plan.q); // the near tile behind the camera is requested first
    assert!(plan.prio[1] < plan.prio[0]);
    assert_eq!(m.quality(&[pose], QualityScore::Max, true), plan.q); // the buffer's flag cannot bring the test back
  }

  #[test]
  fn view_margins_are_all_positive_exactly_when_the_box_test_passes() {
    let (hx, hy) = (0.4f64, 0.3f64);
    let (tx, ty) = (hx.tan() as f32, hy.tan() as f32);
    let (mut inside, mut outside) = (0, 0);
    for i in 0..6000u32 {
      let u = |k: u32| ((i.wrapping_mul(2654435761).wrapping_add(k.wrapping_mul(40503)) >> 8) % 2001) as f32 / 100.0 - 10.0; // -10..10
      let (c, h) = ([u(1), u(2), u(3)], [u(4).abs() / 4.0 + 0.05, u(5).abs() / 4.0 + 0.05, u(6).abs() / 4.0 + 0.05]);
      let corners = box_corners([c[0] - h[0], c[1] - h[1], c[2] - h[2]], [c[0] + h[0], c[1] + h[1], c[2] + h[2]]);
      if corners.iter().any(|p| p[2] > 0.0 && p[2] < 0.02) {
        continue; // the box test's near distance (0.01) has no margin
      }
      let m = view_margins(&corners, hx, hy);
      if m.iter().any(|v| v.abs() < 1e-3) {
        continue; // on a side's plane within rounding
      }
      let seen = box_in_view(&corners, tx, ty);
      assert_eq!(m.iter().all(|&v| v > 0.0), seen, "{corners:?} {m:?}");
      if seen { inside += 1 } else { outside += 1 }
    }
    assert!(inside > 300 && outside > 300, "{inside} {outside}");
    // a long box across the view, every corner outside it: in view, all margins positive
    let stick = box_corners([-50.0, -0.5, 5.0], [50.0, 0.5, 6.0]);
    assert!(view_margins(&stick, 0.785, 0.785).iter().all(|&v| v > 0.0));
  }

  #[test]
  fn buffer_quality_without_the_view_test_predicts_tiles_out_of_view() {
    let m = two_tile_model();
    // relies on f_ld being exactly 0 at the stump's split for the in-view tile alone (view_test true: it is the median)
    let pose = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    let score = QualityScore::Max;
    assert_eq!(m.plan_at(&m.trace.frames[0].transform_matrix).q[1], 0.0); // request priorities: out of view is 0
    let on = m.quality(&[pose], score, true);
    assert_eq!(on[1], 0.0);
    assert!(on[0] > 0.0);
    let off = m.quality(&[pose], score, false);
    assert!(off[1] > 0.0 && off[1] > off[0], "{off:?}"); // the near tile behind the camera outranks the far one in view
    assert_eq!(on, m.plan_at(&m.trace.frames[0].transform_matrix).q); // flag true: the buffer's q̂ is the request plan's
    assert!(off[0] < on[0], "{on:?} {off:?}"); // the in-view tile is normalised over both tiles now
    let mut z = two_tile_model();
    z.track_weight = vec![1.0, 0.0];
    assert_eq!(z.quality(&[pose], score, false)[1], 0.0); // weight 0 stays out without the view test
  }

  #[test]
  fn extent_box_makes_a_tile_whose_cell_is_off_screen_visible() {
    // camera at the origin looking along -z (NeRF identity pose), 90 degree FOV; the cell lies far right of the view,
    // its primitives reach into it (a large splat centred off screen, flame_steak 2026-11-25)
    let cat = serde_json::json!({"tile_min_corners": [[50.0, -1.0, -6.0]], "tile_max_corners": [[52.0, 1.0, -5.0]],
                                 "tile_min_extent": [[-1.0, -1.0, -6.0]], "tile_max_extent": [[52.0, 1.0, -5.0]]});
    let id = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    let seen = |vb| {
      let (mn, mx) = super::view_boxes(&cat, vb).unwrap();
      super::tiles_in_view(&mn, &mx, &id, std::f64::consts::FRAC_PI_2, 16, 16)[0]
    };
    assert!(!seen(super::VisBox::Cell));
    assert!(seen(super::VisBox::Extent));
    assert!(super::view_boxes(&serde_json::json!({"tile_min_corners": [[0.0, 0.0, 0.0]], "tile_max_corners": [[1.0, 1.0, 1.0]]}), super::VisBox::Extent).is_err());
  }

  #[test]
  fn spec_trained_on_one_box_is_refused_under_the_other() {
    // a model trained on extent boxes, run with the cell in-view test, would rank on v_k it never saw
    let raw = serde_json::json!({"kind": "client", "cols": [], "model_txt": "m.txt", "weight_key": "track_weight", "tile_min": [],
                                 "tile_max": [], "tile_n": [], "width": 16, "height": 16, "static": {}, "visibility_box": "extent"});
    let trace = || super::Trace { camera_angle_x: 1.0, frames: vec![] };
    let cat = serde_json::json!({});
    let e = super::TileModel::new(raw.clone(), "", &cat, trace(), super::VisBox::Cell).err().unwrap();
    assert!(format!("{e}").contains("trained on extent boxes"), "{e}");
    // past the box check (fails later on the empty model text)
    let e = super::TileModel::new(raw.clone(), "", &cat, trace(), super::VisBox::Extent).err().unwrap();
    assert!(!format!("{e}").contains("trained on"), "{e}");
    // a spec without the field is not checked (the extent specs exported before the field existed)
    let mut old = raw.clone();
    old.as_object_mut().unwrap().remove("visibility_box");
    let e = super::TileModel::new(old, "", &cat, trace(), super::VisBox::Cell).err().unwrap();
    assert!(!format!("{e}").contains("trained on"), "{e}");
    assert!(super::VisBox::parse("corner").is_err());
  }
}
