//! Viewport predictor: linear regression per 6-DoF component over the last `HISTORY_S` of poses, evaluated at any
//! future time (L3GS §3.3: 0.5 s history, 1 s ahead). Position: x, y, z each fit as a + b·t. Orientation: each pose's
//! rotation as a rotation vector relative to the newest one (log map of R_newest^T R_i, 3 components, no wrap-around
//! or gimbal lock while the head turns < 180° in 0.5 s), each component fit as a + b·t, the fit at the target time
//! mapped back (exp map) and applied to R_newest. Poses are NeRF camera-to-world matrices, row major (trace rows):
//! rotation in [0..3][0..3], position in column 3.

use std::collections::VecDeque;

/// Seconds of pose history the fit uses.
pub const HISTORY_S: f64 = 0.5;

pub type C2w = [[f32; 4]; 4];
type M3 = [[f64; 3]; 3];

#[derive(Debug, Clone, Default)]
pub struct PosePredictor {
  samples: VecDeque<(f64, [f64; 3], M3)>,
}

fn split(c: &C2w) -> ([f64; 3], M3) {
  let mut r = [[0.0; 3]; 3];
  for i in 0..3 {
    for j in 0..3 {
      r[i][j] = c[i][j] as f64;
    }
  }
  ([c[0][3] as f64, c[1][3] as f64, c[2][3] as f64], r)
}

fn join(p: [f64; 3], r: M3) -> C2w {
  let mut c = [[0.0f32; 4]; 4];
  for i in 0..3 {
    for j in 0..3 {
      c[i][j] = r[i][j] as f32;
    }
    c[i][3] = p[i] as f32;
  }
  c[3][3] = 1.0;
  c
}

fn mul(a: &M3, b: &M3) -> M3 {
  let mut c = [[0.0; 3]; 3];
  for i in 0..3 {
    for j in 0..3 {
      c[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
    }
  }
  c
}

fn transpose(a: &M3) -> M3 {
  let mut c = [[0.0; 3]; 3];
  for i in 0..3 {
    for j in 0..3 {
      c[i][j] = a[j][i];
    }
  }
  c
}

/// Rotation angle (radians); atan2 form, accurate near 0 where acos of the trace is not (f32 poses).
fn angle(r: &M3) -> f64 {
  let v = [r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]];
  let s = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() / 2.0;
  s.atan2((r[0][0] + r[1][1] + r[2][2] - 1.0) / 2.0)
}

/// Rotation vector (axis x angle) of a rotation matrix.
fn log_so3(r: &M3) -> [f64; 3] {
  let th = angle(r);
  let v = [r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]];
  if th < 1e-6 {
    return [v[0] / 2.0, v[1] / 2.0, v[2] / 2.0];
  }
  if std::f64::consts::PI - th < 1e-3 {
    // near 180°: axis from the diagonal, signs from the largest component's row
    let k = (0..3).max_by(|&a, &b| r[a][a].partial_cmp(&r[b][b]).unwrap()).unwrap();
    let mut a = [0.0; 3];
    a[k] = ((r[k][k] + 1.0) / 2.0).max(0.0).sqrt();
    for j in 0..3 {
      if j != k {
        a[j] = (r[k][j] + r[j][k]) / (4.0 * a[k]);
      }
    }
    let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    return [a[0] / n * th, a[1] / n * th, a[2] / n * th];
  }
  let s = th / (2.0 * th.sin());
  [v[0] * s, v[1] * s, v[2] * s]
}

/// Rotation matrix of a rotation vector (Rodrigues).
fn exp_so3(w: [f64; 3]) -> M3 {
  let th = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
  let k = [[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]];
  let k2 = mul(&k, &k);
  let (a, b) = if th < 1e-6 { (1.0, 0.5) } else { (th.sin() / th, (1.0 - th.cos()) / (th * th)) };
  let mut r = [[0.0; 3]; 3];
  for i in 0..3 {
    for j in 0..3 {
      r[i][j] = if i == j { 1.0 } else { 0.0 } + a * k[i][j] + b * k2[i][j];
    }
  }
  r
}

/// Least-squares line through (t_i, x_i), evaluated at `t` (the mean for a single sample).
fn fit_eval(ts: &[f64], xs: &[f64], t: f64) -> f64 {
  let n = ts.len() as f64;
  let (tm, xm) = (ts.iter().sum::<f64>() / n, xs.iter().sum::<f64>() / n);
  let stt: f64 = ts.iter().map(|&u| (u - tm) * (u - tm)).sum();
  if stt < 1e-12 {
    return xm;
  }
  let b = ts.iter().zip(xs).map(|(&u, &x)| (u - tm) * (x - xm)).sum::<f64>() / stt;
  xm + b * (t - tm)
}

impl PosePredictor {
  pub fn new() -> Self {
    Self::default()
  }

  /// A pose observed at time `t` (seconds, any clock that the caller also uses for `predict`). Out-of-order or repeated
  /// times are ignored.
  pub fn push(&mut self, t: f64, c2w: &C2w) {
    if self.samples.back().is_some_and(|s| t <= s.0) {
      return;
    }
    let (p, r) = split(c2w);
    self.samples.push_back((t, p, r));
    while self.samples.front().is_some_and(|s| s.0 < t - HISTORY_S - 1e-9) {
      self.samples.pop_front();
    }
  }

  /// Time of the newest pose.
  pub fn latest_t(&self) -> Option<f64> {
    self.samples.back().map(|s| s.0)
  }

  /// The pose predicted for time `t`; None before the first pose.
  pub fn predict(&self, t: f64) -> Option<C2w> {
    let &(t0, _, r0) = self.samples.back()?;
    let ts: Vec<f64> = self.samples.iter().map(|s| s.0 - t0).collect();
    let tau = t - t0;
    let r0t = transpose(&r0);
    let rv: Vec<[f64; 3]> = self.samples.iter().map(|s| log_so3(&mul(&r0t, &s.2))).collect();
    let mut p = [0.0; 3];
    let mut w = [0.0; 3];
    for j in 0..3 {
      p[j] = fit_eval(&ts, &self.samples.iter().map(|s| s.1[j]).collect::<Vec<_>>(), tau);
      w[j] = fit_eval(&ts, &rv.iter().map(|v| v[j]).collect::<Vec<_>>(), tau);
    }
    Some(join(p, mul(&r0, &exp_so3(w))))
  }

  /// The poses a client buffer values tiles at: `now` (the pose at time `t`) and the poses predicted ¼, ½, ¾ and 1 x
  /// `horizon_s` ahead (`now` where there is no history yet). One copy for the Rust client and the browser.
  pub fn ahead(&self, t: f64, now: &C2w, horizon_s: f64) -> Vec<C2w> {
    std::iter::once(*now).chain((1..=4).map(|k| self.predict(t + horizon_s * k as f64 / 4.0).unwrap_or(*now))).collect()
  }
}

/// Position error (scene units) and rotation error (degrees, angle of the relative rotation) of `pred` against `truth`.
pub fn pose_error(pred: &C2w, truth: &C2w) -> (f64, f64) {
  let (pp, rp) = split(pred);
  let (pt, rt) = split(truth);
  let d = ((pp[0] - pt[0]).powi(2) + (pp[1] - pt[1]).powi(2) + (pp[2] - pt[2]).powi(2)).sqrt();
  (d, angle(&mul(&transpose(&rp), &rt)).to_degrees())
}

/// One prediction scored against the observed pose nearest its target time.
#[derive(Debug, Clone, Copy)]
pub struct ErrorRow {
  pub t_made: f64,
  pub t_target: f64,
  pub t_true: f64,
  pub pos_err: f64,
  pub ang_err_deg: f64,
}

/// Predictions waiting for the observed pose of their target time.
#[derive(Debug, Clone, Default)]
pub struct ErrorLog {
  pending: VecDeque<(f64, f64, C2w)>,
  last: Option<(f64, C2w)>,
}

impl ErrorLog {
  pub fn new() -> Self {
    Self::default()
  }

  pub fn predicted(&mut self, t_made: f64, t_target: f64, c2w: C2w) {
    self.pending.push_back((t_made, t_target, c2w));
  }

  /// A pose observed at `t`: scores every prediction whose target time has passed, against the nearer of this pose
  /// and the one before it.
  pub fn observe(&mut self, t: f64, c2w: &C2w) -> Vec<ErrorRow> {
    let mut out = Vec::new();
    while let Some(&(t_made, t_target, pred)) = self.pending.front() {
      if t_target > t {
        break;
      }
      let (tt, truth) = match self.last {
        Some((tl, cl)) if (t_target - tl).abs() < (t - t_target).abs() => (tl, cl),
        _ => (t, *c2w),
      };
      let (pos_err, ang_err_deg) = pose_error(&pred, &truth);
      out.push(ErrorRow { t_made, t_target, t_true: tt, pos_err, ang_err_deg });
      self.pending.pop_front();
    }
    self.last = Some((t, *c2w));
    out
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn pose(p: [f64; 3], w: [f64; 3]) -> C2w {
    join(p, exp_so3(w))
  }

  #[test]
  fn log_exp_round_trip() {
    for w in [[0.0, 0.0, 0.0], [0.3, -0.2, 0.1], [0.0, 0.0, 3.1], [1.0, 2.0, -0.5], [0.0, 3.14159, 0.0]] {
      let back = log_so3(&exp_so3(w));
      for j in 0..3 {
        assert!((back[j] - w[j]).abs() < 1e-4, "{w:?} -> {back:?}");
      }
    }
  }

  #[test]
  fn constant_velocity_and_turn_rate_extrapolate_exactly() {
    // 1 unit/s along x, 0.5 rad/s about y, sampled at 15 fps for 0.5 s; predict 1 s past the newest
    let mut p = PosePredictor::new();
    for i in 0..=7 {
      let t = i as f64 / 15.0;
      p.push(t, &pose([t, 2.0, 0.0], [0.0, 0.5 * t, 0.0]));
    }
    let t1 = 7.0 / 15.0 + 1.0;
    let (pos, ang) = pose_error(&p.predict(t1).unwrap(), &pose([t1, 2.0, 0.0], [0.0, 0.5 * t1, 0.0]));
    assert!(pos < 1e-5 && ang < 1e-3, "{pos} {ang}");
  }

  #[test]
  fn only_the_last_half_second_counts() {
    // 2 s at rest, then 0.5 s moving at 2 units/s: the fit follows the motion, not the rest
    let mut p = PosePredictor::new();
    for i in 0..=30 {
      let t = i as f64 / 15.0;
      p.push(t, &pose([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]));
    }
    let t_move = 2.0;
    for i in 1..=8 {
      let t = t_move + i as f64 / 15.0;
      p.push(t, &pose([2.0 * (t - t_move), 0.0, 0.0], [0.0, 0.0, 0.0]));
    }
    let tn = p.latest_t().unwrap();
    let x = p.predict(tn + 1.0).unwrap()[0][3] as f64;
    assert!((x - 2.0 * (tn + 1.0 - t_move)).abs() < 1e-3, "{x}");
  }

  #[test]
  fn ahead_is_now_then_four_steps_to_the_horizon() {
    let at = |x: f32| [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    let mut p = PosePredictor::new();
    assert_eq!(p.ahead(0.0, &at(5.0), 1.0), vec![at(5.0); 5], "no history: the current pose throughout");
    for i in 0..=10 {
      p.push(i as f64 * 0.05, &at(2.0 * i as f32 * 0.05)); // 2 units a second along x
    }
    let xs: Vec<f32> = p.ahead(0.5, &at(1.0), 1.0).iter().map(|m| m[0][3]).collect();
    for (x, want) in xs.iter().zip([1.0, 1.5, 2.0, 2.5, 3.0]) {
      assert!((x - want).abs() < 1e-4, "{xs:?}");
    }
  }

  #[test]
  fn single_pose_and_no_pose() {
    let mut p = PosePredictor::new();
    assert!(p.predict(1.0).is_none());
    let c = pose([1.0, 2.0, 3.0], [0.1, 0.2, 0.3]);
    p.push(0.0, &c);
    let (pos, ang) = pose_error(&p.predict(5.0).unwrap(), &c);
    assert!(pos < 1e-6 && ang < 1e-3);
  }

  #[test]
  fn turn_across_180_degrees_has_no_wraparound() {
    // yaw passes through pi during the history: rotation vectors relative to the newest pose stay small
    let mut p = PosePredictor::new();
    for i in 0..=7 {
      let t = i as f64 / 15.0;
      p.push(t, &pose([0.0; 3], [0.0, 3.0 + 1.0 * t, 0.0]));
    }
    let t1 = 7.0 / 15.0 + 0.5;
    let (_, ang) = pose_error(&p.predict(t1).unwrap(), &pose([0.0; 3], [0.0, 3.0 + t1, 0.0]));
    assert!(ang < 1e-3, "{ang}");
  }

  #[test]
  fn error_log_scores_once_target_passed() {
    let mut e = ErrorLog::new();
    e.predicted(0.0, 1.0, pose([1.0, 0.0, 0.0], [0.0; 3]));
    assert!(e.observe(0.5, &pose([0.0; 3], [0.0; 3])).is_empty());
    assert!(e.observe(0.98, &pose([0.0, 0.0, 0.0], [0.0; 3])).is_empty());
    let rows = e.observe(1.05, &pose([3.0, 0.0, 0.0], [0.0, 0.1, 0.0])); // 0.98 is nearer to 1.0 than 1.05
    assert_eq!(rows.len(), 1);
    assert!((rows[0].t_true - 0.98).abs() < 1e-12 && (rows[0].pos_err - 1.0).abs() < 1e-6 && rows[0].ang_err_deg < 1e-3);
  }
}
