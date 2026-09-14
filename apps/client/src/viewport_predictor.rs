//! Viewport 預測器：吃一段歷史軌跡，吐出未來一段時間的預測軌跡。
//! `ViewportPredictor` 是 trait，方便之後替換不同的預測演算法；
//! `LinearExtrapolationPredictor` 是 baseline。

#[derive(Debug, Clone, Copy)]
pub struct ViewportSample {
    /// 相機在世界座標的位置 (不是 view_matrix 的平移分量，見 camera_math.rs 的說明)。
    pub position: [f32; 3],
    /// 朝向，四元數 (w, x, y, z)，跟 camera_math::view_matrix_to_quat 回傳的格式一致。
    pub rotation: [f32; 4],
    pub timestamp_ms: f64,
}

/// 任何 viewport predictor 都要實作這個 trait。
/// history 依時間由舊到新排序。
/// 回傳從「現在」起、每隔 step_ms、一路到 horizon_ms 為止的一系列預測 viewport
/// (不含 history 裡最後一筆本身)。用軌跡而不是單點，是因為資料不會馬上到——
/// 決策視窗評估的是「這段時間內」使用者可能看到哪些 tile，不是只看終點那一瞬間。
pub trait ViewportPredictor: Send + Sync {
    fn predict_trajectory(
        &self,
        history: &[ViewportSample],
        horizon_ms: f64,
        step_ms: f64,
    ) -> Vec<ViewportSample>;
}

/// Baseline：用最近 window_size 筆樣本算線性速度，外插整條軌跡。
/// 旋轉部分用最近兩筆做 slerp，同樣的 t 往外插。
pub struct LinearExtrapolationPredictor {
    pub window_size: usize,
}

impl Default for LinearExtrapolationPredictor {
    fn default() -> Self {
        Self { window_size: 5 }
    }
}

impl ViewportPredictor for LinearExtrapolationPredictor {
    fn predict_trajectory(
        &self,
        history: &[ViewportSample],
        horizon_ms: f64,
        step_ms: f64,
    ) -> Vec<ViewportSample> {
        let n = history.len();
        if n == 0 || step_ms <= 0.0 {
            return Vec::new();
        }

        let last = history[n - 1];
        let mut steps = Vec::new();
        let mut t = step_ms;
        while t <= horizon_ms {
            steps.push(t);
            t += step_ms;
        }
        if steps.is_empty() {
            return Vec::new();
        }

        if n == 1 {
            // 只有一筆樣本，沒有速度可以估，整條軌跡都停在原地。
            return steps
                .into_iter()
                .map(|dt| ViewportSample { timestamp_ms: last.timestamp_ms + dt, ..last })
                .collect();
        }

        let w = self.window_size.min(n);
        let recent = &history[n - w..];
        let first = recent[0];
        let dt_hist = (last.timestamp_ms - first.timestamp_ms).max(1.0);

        let vel = [
            (last.position[0] - first.position[0]) / dt_hist as f32,
            (last.position[1] - first.position[1]) / dt_hist as f32,
            (last.position[2] - first.position[2]) / dt_hist as f32,
        ];

        let prev = recent[recent.len().saturating_sub(2)];
        let step_dt = (last.timestamp_ms - prev.timestamp_ms).max(1.0);

        steps
            .into_iter()
            .map(|dt| {
                let position = [
                    last.position[0] + vel[0] * dt as f32,
                    last.position[1] + vel[1] * dt as f32,
                    last.position[2] + vel[2] * dt as f32,
                ];
                let t_slerp = 1.0 + (dt / step_dt) as f32; // t>1 代表往外插
                let rotation = slerp(prev.rotation, last.rotation, t_slerp);
                ViewportSample { position, rotation, timestamp_ms: last.timestamp_ms + dt }
            })
            .collect()
    }
}

fn quat_dot(a: [f32; 4], b: [f32; 4]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

fn quat_normalize(q: [f32; 4]) -> [f32; 4] {
    let n = quat_dot(q, q).sqrt().max(1e-8);
    [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
}

/// 允許 t 超過 [0,1] 做外插；t=0 回傳 a，t=1 回傳 b。
fn slerp(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let mut b = b;
    let mut cos_theta = quat_dot(a, b);
    if cos_theta < 0.0 {
        b = [-b[0], -b[1], -b[2], -b[3]];
        cos_theta = -cos_theta;
    }
    if cos_theta > 0.9995 {
        let lerp = [
            a[0] + t * (b[0] - a[0]),
            a[1] + t * (b[1] - a[1]),
            a[2] + t * (b[2] - a[2]),
            a[3] + t * (b[3] - a[3]),
        ];
        return quat_normalize(lerp);
    }
    let theta_0 = cos_theta.acos();
    let theta = theta_0 * t;
    let sin_theta_0 = theta_0.sin();
    let s0 = (theta_0 - theta).sin() / sin_theta_0;
    let s1 = theta.sin() / sin_theta_0;
    quat_normalize([
        a[0] * s0 + b[0] * s1,
        a[1] * s0 + b[1] * s1,
        a[2] * s0 + b[2] * s1,
        a[3] * s0 + b[3] * s1,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_history_returns_empty() {
        let p = LinearExtrapolationPredictor::default();
        let traj = p.predict_trajectory(&[], 1000.0, 200.0);
        assert!(traj.is_empty());
    }

    #[test]
    fn constant_velocity_extrapolates_linearly() {
        let p = LinearExtrapolationPredictor { window_size: 3 };
        let history = vec![
            ViewportSample { position: [0.0, 0.0, 0.0], rotation: [1.0, 0.0, 0.0, 0.0], timestamp_ms: 0.0 },
            ViewportSample { position: [1.0, 0.0, 0.0], rotation: [1.0, 0.0, 0.0, 0.0], timestamp_ms: 100.0 },
            ViewportSample { position: [2.0, 0.0, 0.0], rotation: [1.0, 0.0, 0.0, 0.0], timestamp_ms: 200.0 },
        ];
        // 速度是 1 unit / 100ms，預測 200ms 後應該在 x=4
        let traj = p.predict_trajectory(&history, 200.0, 200.0);
        assert_eq!(traj.len(), 1);
        assert!((traj[0].position[0] - 4.0).abs() < 1e-4, "got {:?}", traj[0].position);
    }
}