//! Visibility test of an AABB against the camera frustum: the separating-plane test of gsmoq-rank
//! (`tile_model::box_in_view`, the test of the client-ranked ranking and the buffer), in camera space with
//! tan_fovx/tan_fovy. A test on the corners alone (visible if one corner is in view) misses a box that crosses
//! the view with all its corners outside.

use crate::camera_math::quat_to_rot_matrix;
use gsmoq_rank::tile_model::{box_corners, box_in_view};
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
    let r = quat_to_rot_matrix(viewport.rotation);
    let corners = box_corners(min_corner, max_corner).map(|c| world_to_camera(c, &r, viewport.position));
    box_in_view(&corners, tan_fovx, tan_fovy)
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
    fn long_tile_across_the_view_with_all_corners_outside_is_visible() {
        // spans x = -50..50 at z = 5..6: every corner is outside the 45 degree half angle, the middle is in view
        let vp = identity_viewport([0.0, 0.0, 0.0]);
        assert!(aabb_visible([-50.0, -0.5, 5.0], [50.0, 0.5, 6.0], &vp, 1.0, 1.0));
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