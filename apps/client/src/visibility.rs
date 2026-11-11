//! Visibility test of an AABB against the camera frustum (port of the Python batched_check_tiles_visible):
//! visible if any of the 8 corners is in front of the camera and inside the FOV, or the camera is inside the AABB.
//!
//! The check is done in camera space by comparing against tan_fovx/tan_fovy, equivalent to the NDC test for a
//! symmetric frustum but without building the 4x4 projection matrix.

use crate::camera_math::quat_to_rot_matrix;
use crate::viewport_predictor::ViewportSample;

/// World point to camera coordinates: p_cam = R_w2c * (p_world - cam_pos).
/// The camera looks along +Z (3DGS/COLMAP convention: z_view > 0 is in front), as in subscriber.rs::get_projection_matrix.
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

/// Visibility of an AABB from one viewport.
pub fn aabb_visible(
    min_corner: [f32; 3],
    max_corner: [f32; 3],
    viewport: &ViewportSample,
    tan_fovx: f32,
    tan_fovy: f32,
) -> bool {
    // Camera inside the AABB (checked first: cheaper, skips the trigonometry)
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

    // Any corner in front of the camera and inside the FOV
    corners.iter().any(|&c| {
        let p_cam = world_to_camera(c, &r, viewport.position);
        let z = p_cam[2];
        if z <= 0.0 {
            return false; // behind the camera
        }
        p_cam[0].abs() <= z * tan_fovx && p_cam[1].abs() <= z * tan_fovy
    })
}

/// aabb_visible over a whole predicted trajectory: visible from any point means visible in this decision window,
/// since data arrives late and what matters is what the user may see in the meantime, not only at the end.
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
        // identity rotation: camera looks along +Z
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
        // tan_fovx=1.0 is a 45 degree half angle; the x offset is far outside it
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