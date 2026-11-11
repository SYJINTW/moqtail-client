//! view_matrix <-> (quaternion, position) conversion.
//!
//! view_matrix has the layout `load_traces_from_nerf_json` builds: column-major 4x4, rotation R_w2c,
//! translation t_w2c = -R_w2c * cam_pos (not cam_pos itself; easy to confuse, so the tests pin it).

use spatial_math::rot_to_quat;

/// Rotation of a view_matrix as a quaternion (w, x, y, z); the value ViewportSample.rotation carries.
pub fn view_matrix_to_quat(view_matrix: &[f32; 16]) -> [f32; 4] {
    // view_matrix is column-major: M[row][col] = view_matrix[col*4 + row].
    // Rotation submatrix (row-major, the shape rot_to_quat expects):
    let m = [
        [view_matrix[0], view_matrix[4], view_matrix[8]],
        [view_matrix[1], view_matrix[5], view_matrix[9]],
        [view_matrix[2], view_matrix[6], view_matrix[10]],
    ];
    rot_to_quat(m)
}

/// Camera position in world coordinates (not the translation part: t_w2c = -R * cam_pos).
pub fn view_matrix_to_cam_pos(view_matrix: &[f32; 16]) -> [f32; 3] {
    // R_w2c (row-major)
    let r = [
        [view_matrix[0], view_matrix[4], view_matrix[8]],
        [view_matrix[1], view_matrix[5], view_matrix[9]],
        [view_matrix[2], view_matrix[6], view_matrix[10]],
    ];
    let t = [view_matrix[12], view_matrix[13], view_matrix[14]]; // t_w2c
    // cam_pos = -R^T * t_w2c (R is orthogonal, R^-1 = R^T)
    [
        -(r[0][0] * t[0] + r[1][0] * t[1] + r[2][0] * t[2]),
        -(r[0][1] * t[0] + r[1][1] * t[1] + r[2][1] * t[2]),
        -(r[0][2] * t[0] + r[1][2] * t[1] + r[2][2] * t[2]),
    ]
}

/// Quaternion (w,x,y,z) -> R_w2c, row-major 3x3; inverse of rot_to_quat (matrix_to_quaternion).
pub fn quat_to_rot_matrix(q: [f32; 4]) -> [[f32; 3]; 3] {
    let [w, x, y, z] = q;
    let n = (w * w + x * x + y * y + z * z).sqrt().max(1e-8);
    let (w, x, y, z) = (w / n, x / n, y / n, z / n);

    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

/// (quaternion, cam_pos) -> view_matrix, same layout as load_traces_from_nerf_json; inverse of
/// view_matrix_to_quat + view_matrix_to_cam_pos. Rebuilds predicted viewports for the frustum test in visibility.rs.
pub fn quat_to_view_matrix(rotation: [f32; 4], cam_pos: [f32; 3]) -> [f32; 16] {
    let r = quat_to_rot_matrix(rotation); // R_w2c, row-major r[row][col]

    // t_w2c = -R_w2c * cam_pos
    let t = [
        -(r[0][0] * cam_pos[0] + r[0][1] * cam_pos[1] + r[0][2] * cam_pos[2]),
        -(r[1][0] * cam_pos[0] + r[1][1] * cam_pos[1] + r[1][2] * cam_pos[2]),
        -(r[2][0] * cam_pos[0] + r[2][1] * cam_pos[1] + r[2][2] * cam_pos[2]),
    ];

    // column-major, as in load_traces_from_nerf_json
    [
        r[0][0], r[1][0], r[2][0], 0.0,
        r[0][1], r[1][1], r[2][1], 0.0,
        r[0][2], r[1][2], r[2][2], 0.0,
        t[0],    t[1],    t[2],    1.0,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() < eps
    }

    #[test]
    fn round_trip_identity() {
        // identity rotation at the origin gives the identity view matrix
        let q = [1.0, 0.0, 0.0, 0.0];
        let pos = [0.0, 0.0, 0.0];
        let vm = quat_to_view_matrix(q, pos);
        let expected = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        for i in 0..16 {
            assert!(approx_eq(vm[i], expected[i], 1e-5), "index {}: {} != {}", i, vm[i], expected[i]);
        }
    }

    #[test]
    fn round_trip_arbitrary() {
        // 90 degree rotation about Y plus translation must round-trip through quat -> view_matrix -> quat/pos
        let half = (std::f32::consts::FRAC_PI_2 / 2.0).sin();
        let cos_half = (std::f32::consts::FRAC_PI_2 / 2.0).cos();
        let q = [cos_half, 0.0, half, 0.0]; // rotation about Y
        let pos = [1.5, -2.0, 3.25];

        let vm = quat_to_view_matrix(q, pos);
        let q2 = view_matrix_to_quat(&vm);
        let pos2 = view_matrix_to_cam_pos(&vm);

        // q and -q are the same rotation; compare absolute values
        let dot: f32 = q.iter().zip(q2.iter()).map(|(a, b)| a * b).sum();
        assert!(dot.abs() > 0.999, "quat round-trip mismatch: {:?} vs {:?}", q, q2);

        for i in 0..3 {
            assert!(approx_eq(pos[i], pos2[i], 1e-3), "pos[{}]: {} != {}", i, pos[i], pos2[i]);
        }
    }
}