//! Request policy (`--request-policy`): which (tile, layer) to ask for, in what order, at which subscriber priority.
//!
//! The scheduler (`scheduler.rs::viewport_aware_scheduler`) owns the mechanism: decision
//! window, predictors, status/dependency checks, byte budget, sending `NetworkCommand`s.
//! A `RequestPolicy` only ranks. Select with `--request-policy` (`from_name`).
//!
//! Subscriber priority reaches the relay in SUBSCRIBE and orders the relay → client streams
//! (`moqtail-relay` `compute_stream_priority`: lower number = more urgent, subscriber priority
//! dominates, the publisher's priority breaks ties).

use crate::scene_model::{LayerInfo, TileInfo};
use crate::viewport_predictor::ViewportSample;
use crate::visibility::visible_in_window;

pub struct Pick<'a> {
    pub tile: &'a TileInfo,
    pub layer: &'a LayerInfo,
    /// Subscriber priority sent in SUBSCRIBE (lower = more urgent).
    pub priority: u8,
    pub visible: bool,
}

pub struct RequestInput<'a, 't> {
    pub tiles: &'a [TileInfo],
    /// Predicted viewports over the decision horizon.
    pub trajectory: &'t [ViewportSample],
    pub position: [f32; 3],
    pub tan_fovx: f32,
    pub tan_fovy: f32,
}

pub trait RequestPolicy: Send + Sync {
    /// Every (tile, layer), best first. The scheduler skips active, dependency-blocked and
    /// over-budget items, so return all of them.
    fn rank<'a>(&self, input: &RequestInput<'a, '_>) -> Vec<Pick<'a>>;

    /// Cold start: must request every base layer (the render thread waits for data before it
    /// emits the first viewport). `initial` = first trace pose. Default: tile order, priority 0.
    fn cold_start<'a>(
        &self,
        tiles: &'a [TileInfo],
        _initial: Option<&ViewportSample>,
        _tan_fovx: f32,
        _tan_fovy: f32,
    ) -> Vec<Pick<'a>> {
        tiles
            .iter()
            .flat_map(|tile| tile.layers.iter().map(move |layer| (tile, layer)))
            .filter(|(_, layer)| layer.dependency.is_empty())
            .map(|(tile, layer)| Pick { tile, layer, priority: 0, visible: false })
            .collect()
    }
}

pub fn from_name(name: &str) -> Box<dyn RequestPolicy> {
    match name {
        "original" => Box::new(OriginalPolicy),
        "vd_lod" => Box::new(VdLodPolicy::default()),
        other => panic!("unknown --request-policy {other} (original | vd_lod)"),
    }
}

fn center(tile: &TileInfo) -> [f32; 3] {
    let (a, b) = (tile.bounding_box.min, tile.bounding_box.max);
    [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, (a[2] + b[2]) / 2.0]
}

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// The testbed's original ranking (was `scheduler.rs::score_and_sort`): visible > base layer > near.
/// Priority 0 if visible in the window, else 2.
pub struct OriginalPolicy;

impl RequestPolicy for OriginalPolicy {
    fn rank<'a>(&self, input: &RequestInput<'a, '_>) -> Vec<Pick<'a>> {
        let mut scored: Vec<(Pick<'a>, bool, f32)> = Vec::new();
        for tile in input.tiles {
            let d = dist(center(tile), input.position);
            let visible = visible_in_window(
                tile.bounding_box.min, tile.bounding_box.max,
                input.trajectory, input.tan_fovx, input.tan_fovy,
            );
            for layer in &tile.layers {
                let priority = if visible { 0 } else { 2 };
                scored.push((Pick { tile, layer, priority, visible }, layer.dependency.is_empty(), d));
            }
        }
        scored.sort_by(|a, b| {
            b.0.visible
                .cmp(&a.0.visible)
                .then(b.1.cmp(&a.1))
                .then(a.2.partial_cmp(&b.2).unwrap())
        });
        scored.into_iter().map(|(p, _, _)| p).collect()
    }
}

/// Tile-Based baseline from the VCUTS paper (`vd_lod`): view/distance tile utility, no Gaussian
/// weight. This is the baseline VCUTS beats, not VCUTS. VCUTS is two-level: tile utility from a
/// per-scene learned model (`ml`) or the explicit `v_lod_w` (visibility x W_k = sum of per-Gaussian
/// weights), plus per-Gaussian weight order inside each tile. See `VCUTS/.claude/PLAN.md`,
/// `VCUTS/selection_core.py::compute_raw_scores` and `sort_tiles`.
///   U(k, l) = v_k / (d_k + eps) * ln(beta * (l + 1)),  v_k = 1 if visible else 0.01
///   key     = U(k, l) / size_bytes(k, l)
/// Same order is used for the cold start, from the first trace pose.
/// ponytail: divides by per-layer bytes (VCUTS's `sort_tiles` uses per-tile bytes).
pub struct VdLodPolicy {
    pub beta: f64,
}

impl Default for VdLodPolicy {
    fn default() -> Self {
        Self { beta: 10.0 }
    }
}

const INVISIBLE_PRIORITY_EPS: f64 = 1e-2;
const DISTANCE_EPS: f64 = 1e-3;

impl RequestPolicy for VdLodPolicy {
    fn rank<'a>(&self, input: &RequestInput<'a, '_>) -> Vec<Pick<'a>> {
        let mut scored: Vec<(Pick<'a>, f64)> = Vec::new();
        for tile in input.tiles {
            let d = dist(center(tile), input.position) as f64;
            let visible = visible_in_window(
                tile.bounding_box.min, tile.bounding_box.max,
                input.trajectory, input.tan_fovx, input.tan_fovy,
            );
            let v = if visible { 1.0 } else { INVISIBLE_PRIORITY_EPS };
            for layer in &tile.layers {
                let u = v / (d + DISTANCE_EPS) * (self.beta * (layer.layer_id as f64 + 1.0)).ln();
                let key = u / layer.size_bytes.max(1) as f64;
                let priority = if visible { 0 } else { 2 };
                scored.push((Pick { tile, layer, priority, visible }, key));
            }
        }
        // Stable sort, descending key: ties keep manifest order, like np.argsort(kind="stable").
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        scored.into_iter().map(|(p, _)| p).collect()
    }

    fn cold_start<'a>(
        &self,
        tiles: &'a [TileInfo],
        initial: Option<&ViewportSample>,
        tan_fovx: f32,
        tan_fovy: f32,
    ) -> Vec<Pick<'a>> {
        let Some(vp) = initial else {
            return tiles
                .iter()
                .flat_map(|t| t.layers.iter().map(move |l| (t, l)))
                .filter(|(_, l)| l.dependency.is_empty())
                .map(|(tile, layer)| Pick { tile, layer, priority: 0, visible: false })
                .collect();
        };
        let input = RequestInput {
            tiles,
            trajectory: std::slice::from_ref(vp),
            position: vp.position,
            tan_fovx,
            tan_fovy,
        };
        self.rank(&input)
            .into_iter()
            .filter(|p| p.layer.dependency.is_empty())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene_model::{BoundingBox, LayerFormat};

    fn tile(id: &str, min: [f32; 3], max: [f32; 3], sizes: &[usize]) -> TileInfo {
        TileInfo {
            tile_id: id.into(),
            bounding_box: BoundingBox { min, max },
            layers: sizes
                .iter()
                .enumerate()
                .map(|(l, &s)| LayerInfo {
                    layer_id: l as u32,
                    track_name: format!("{id}_{l}"),
                    format: LayerFormat::Gaussian,
                    codec: "raw".into(),
                    dependency: (0..l as u32).collect(),
                    num_points: s / 236,
                    size_bytes: s,
                    resolutions: 1.0,
                })
                .collect(),
        }
    }

    fn cam() -> ViewportSample {
        // identity rotation: camera at origin looks along +z
        ViewportSample { position: [0.0, 0.0, 0.0], rotation: [1.0, 0.0, 0.0, 0.0], timestamp_ms: 0.0 }
    }

    #[test]
    fn vd_lod_cold_start_puts_visible_near_tile_first() {
        let tiles = vec![
            tile("tile_0_0_0", [-1.0, -1.0, -6.0], [1.0, 1.0, -5.0], &[1000, 1000]), // behind
            tile("tile_1_0_0", [-1.0, -1.0, 20.0], [1.0, 1.0, 21.0], &[1000, 1000]), // ahead, far
            tile("tile_2_0_0", [-1.0, -1.0, 2.0], [1.0, 1.0, 3.0], &[1000, 1000]),   // ahead, near
        ];
        let vp = cam();
        let picks = VdLodPolicy::default().cold_start(&tiles, Some(&vp), 1.0, 1.0);
        let order: Vec<&str> = picks.iter().map(|p| p.tile.tile_id.as_str()).collect();
        assert_eq!(order, ["tile_2_0_0", "tile_1_0_0", "tile_0_0_0"]);
        assert!(picks.iter().all(|p| p.layer.layer_id == 0));
        assert_eq!(picks.iter().map(|p| p.priority).collect::<Vec<_>>(), [0, 0, 2]);
    }

    #[test]
    fn default_cold_start_is_tile_order_priority_zero() {
        let tiles = vec![
            tile("tile_0_0_0", [-1.0, -1.0, -6.0], [1.0, 1.0, -5.0], &[1000, 1000]),
            tile("tile_2_0_0", [-1.0, -1.0, 2.0], [1.0, 1.0, 3.0], &[1000, 1000]),
        ];
        let vp = cam();
        let picks = OriginalPolicy.cold_start(&tiles, Some(&vp), 1.0, 1.0);
        let order: Vec<&str> = picks.iter().map(|p| p.tile.tile_id.as_str()).collect();
        assert_eq!(order, ["tile_0_0_0", "tile_2_0_0"]);
        assert!(picks.iter().all(|p| p.priority == 0 && p.layer.layer_id == 0));
    }

    #[test]
    fn original_rank_visible_then_base_then_near() {
        let tiles = vec![
            tile("tile_0_0_0", [-1.0, -1.0, -6.0], [1.0, 1.0, -5.0], &[10, 10]),
            tile("tile_1_0_0", [-1.0, -1.0, 2.0], [1.0, 1.0, 3.0], &[10, 10]),
        ];
        let traj = vec![cam()];
        let input = RequestInput { tiles: &tiles, trajectory: &traj, position: [0.0; 3], tan_fovx: 1.0, tan_fovy: 1.0 };
        let got: Vec<String> = OriginalPolicy.rank(&input).iter().map(|p| p.layer.track_name.clone()).collect();
        assert_eq!(got, ["tile_1_0_0_0", "tile_1_0_0_1", "tile_0_0_0_0", "tile_0_0_0_1"]);
    }
}
