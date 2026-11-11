//! Rotation matrix <-> quaternion conversion, independent of any 3D representation (mesh/3DGS/LMG).

/// pytorch3d's `matrix_to_quaternion`, real part first, standardized.
/// pytorch3d's `matrix_to_quaternion`, real part first, standardized.
pub fn rot_to_quat(m: [[f32; 3]; 3]) -> [f32; 4] {
    let (m00, m01, m02) = (m[0][0], m[0][1], m[0][2]);
    let (m10, m11, m12) = (m[1][0], m[1][1], m[1][2]);
    let (m20, m21, m22) = (m[2][0], m[2][1], m[2][2]);

    let q_abs = [
        sqrt_positive(1.0 + m00 + m11 + m22),
        sqrt_positive(1.0 + m00 - m11 - m22),
        sqrt_positive(1.0 - m00 + m11 - m22),
        sqrt_positive(1.0 - m00 - m11 + m22),
    ];
    let candidates = [
        [q_abs[0] * q_abs[0], m21 - m12, m02 - m20, m10 - m01],
        [m21 - m12, q_abs[1] * q_abs[1], m10 + m01, m02 + m20],
        [m02 - m20, m10 + m01, q_abs[2] * q_abs[2], m12 + m21],
        [m10 - m01, m20 + m02, m21 + m12, q_abs[3] * q_abs[3]],
    ];

    let mut best = 0usize;
    for i in 1..4 {
        if q_abs[i] > q_abs[best] {
            best = i;
        }
    }
    let denom = 2.0 * q_abs[best].max(0.1);
    let mut q = [
        candidates[best][0] / denom,
        candidates[best][1] / denom,
        candidates[best][2] / denom,
        candidates[best][3] / denom,
    ];
    if q[0] < 0.0 {
        for c in q.iter_mut() {
            *c = -*c;
        }
    }
    q
}

fn sqrt_positive(x: f32) -> f32 {
    if x > 0.0 { x.sqrt() } else { 0.0 }
}