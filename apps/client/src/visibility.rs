//! AABB 對相機視錐的可見性測試，邏輯對應 Python 版
//! batched_check_tiles_visible：AABB 8 個角點只要有一個落在相機前方且
//! 在 FOV 內，就算可見；或者相機本身在 AABB 內部，也算可見。
//!
//! 跟 Python 版走「組完整投影矩陣 -> clip space -> NDC range check」不同，
//! 這裡直接在相機座標系裡用角度比較 (跟 tan_fovx/tan_fovy 比大小)，
//! 數學上等價於對稱視錐 (無 off-center) 的 NDC 測試，但不用組 4x4 矩陣。

use crate::camera_math::quat_to_rot_matrix;
use crate::viewport_predictor::ViewportSample;

/// 世界座標點轉到相機座標系：p_cam = R_w2c * (p_world - cam_pos)。
/// 相機沿 +Z 看出去，跟 subscriber.rs::get_projection_matrix 的慣例一致
/// (3DGS/COLMAP 慣例：z_view > 0 代表在相機前方)。
fn world_to_camera(p_world: [f32; 3], r: &[[f32; 3]; 3], cam_pos: [f32; 3]) -> [f32; 3] {
    let d = [
        p_world[0] - cam_pos[0],
        p_world[1] - cam_pos[1],
        p_world[2] - cam_pos[2],
    ];
    [
        r[0][0] * d[0] + r[0][1] * d[1] + r[0][2] * d[2],
        r[1][0] * d[0] + r[1][1] * d[1] + r[1][2] * d[2],
        r[2][0] * d[0] + r[2][1] * d[1] + r[2][2] * d[2],
    ]
}

/// 單一 viewport 對一個 AABB 做可見性測試。
pub fn aabb_visible(
    min_corner: [f32; 3],
    max_corner: [f32; 3],
    viewport: &ViewportSample,
    tan_fovx: f32,
    tan_fovy: f32,
) -> bool {
    // 條件 2：相機中心本身在 AABB 內 (先測這個比較便宜，直接跳過三角函數)
    let cam_inside = viewport.position[0] >= min_corner[0]
        && viewport.position[0] <= max_corner[0]
        && viewport.position[1] >= min_corner[1]
        && viewport.position[1] <= max_corner[1]
        && viewport.position[2] >= min_corner[2]
        && viewport.position[2] <= max_corner[2];
    if cam_inside {
        return true;
    }

    let r = quat_to_rot_matrix(viewport.rotation);

    let corners = [
        [min_corner[0], min_corner[1], min_corner[2]],
        [min_corner[0], min_corner[1], max_corner[2]],
        [min_corner[0], max_corner[1], min_corner[2]],
        [min_corner[0], max_corner[1], max_corner[2]],
        [max_corner[0], min_corner[1], min_corner[2]],
        [max_corner[0], min_corner[1], max_corner[2]],
        [max_corner[0], max_corner[1], min_corner[2]],
        [max_corner[0], max_corner[1], max_corner[2]],
    ];

    // 條件 1：任一角點在相機前方且落在 FOV 內
    corners.iter().any(|&c| {
        let p_cam = world_to_camera(c, &r, viewport.position);
        let z = p_cam[2];
        if z <= 0.0 {
            return false; // 在相機後方，對應 Python 版的 w > 0 條件
        }
        p_cam[0].abs() <= z * tan_fovx && p_cam[1].abs() <= z * tan_fovy
    })
}

/// 對一整條預測軌跡跑 aabb_visible，任一個預測點可見，這個 tile 在這個
/// 決策窗口內就算可見——因為資料不會馬上到，關心的是「這段時間內」使用者
/// 可能看到什麼，不是只看軌跡終點那一瞬間。
pub fn visible_in_window(
    min_corner: [f32; 3],
    max_corner: [f32; 3],
    trajectory: &[ViewportSample],
    tan_fovx: f32,
    tan_fovy: f32,
) -> bool {
    trajectory
        .iter()
        .any(|vp| aabb_visible(min_corner, max_corner, vp, tan_fovx, tan_fovy))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity_viewport(pos: [f32; 3]) -> ViewportSample {
        // 單位旋轉：相機看向 +Z
        ViewportSample { position: pos, rotation: [1.0, 0.0, 0.0, 0.0], timestamp_ms: 0.0 }
    }

    #[test]
    fn tile_directly_ahead_is_visible() {
        let vp = identity_viewport([0.0, 0.0, 0.0]);
        assert!(aabb_visible([-1.0, -1.0, 5.0], [1.0, 1.0, 6.0], &vp, 1.0, 1.0));
    }

    #[test]
    fn tile_behind_camera_is_not_visible() {
        let vp = identity_viewport([0.0, 0.0, 0.0]);
        assert!(!aabb_visible([-1.0, -1.0, -6.0], [1.0, 1.0, -5.0], &vp, 1.0, 1.0));
    }

    #[test]
    fn tile_outside_fov_is_not_visible() {
        let vp = identity_viewport([0.0, 0.0, 0.0]);
        // tan_fovx=1.0 代表 45 度半角，x 偏移遠超出這個角度
        assert!(!aabb_visible([50.0, -1.0, 5.0], [52.0, 1.0, 6.0], &vp, 1.0, 1.0));
    }

    #[test]
    fn camera_inside_aabb_is_visible() {
        let vp = identity_viewport([0.0, 0.0, 0.0]);
        assert!(aabb_visible([-5.0, -5.0, -5.0], [5.0, 5.0, 5.0], &vp, 0.1, 0.1));
    }

    #[test]
    fn window_visible_if_any_point_sees_it() {
        let traj = vec![identity_viewport([0.0, 0.0, 0.0])];
        assert!(visible_in_window([-1.0, -1.0, 5.0], [1.0, 1.0, 6.0], &traj, 1.0, 1.0));
    }

    #[test]
    fn window_not_visible_if_no_point_sees_it() {
        let traj = vec![identity_viewport([0.0, 0.0, 0.0])];
        assert!(!visible_in_window([-1.0, -1.0, -6.0], [1.0, 1.0, -5.0], &traj, 1.0, 1.0));
    }
}