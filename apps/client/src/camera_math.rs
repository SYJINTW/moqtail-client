//! 相機的 view_matrix <-> (quaternion, position) 互轉工具。
//!
//! view_matrix 的記憶體佈局跟 `load_traces_from_nerf_json` 組裝的一致：
//! column-major 4x4，旋轉部分是 world-to-camera 矩陣 R_w2c，平移部分是
//! t_w2c = -R_w2c * cam_pos（不是 cam_pos 本身，這是 view matrix 跟
//! "相機在世界座標的位置" 的差別，轉換時容易搞混，這裡特別留了測試盯著它）。

use spatial_math::rot_to_quat;

/// 從 view_matrix 萃取旋轉部分，轉成四元數 (w, x, y, z)。
/// 對應 ViewportSample.rotation 要送出去的值。
pub fn view_matrix_to_quat(view_matrix: &[f32; 16]) -> [f32; 4] {
    // view_matrix 是 column-major：M[row][col] = view_matrix[col*4 + row]。
    // 旋轉子矩陣 (row-major 陣列，跟 rot_to_quat 期待的輸入形狀一致)：
    let m = [
        [view_matrix[0], view_matrix[4], view_matrix[8]],
        [view_matrix[1], view_matrix[5], view_matrix[9]],
        [view_matrix[2], view_matrix[6], view_matrix[10]],
    ];
    rot_to_quat(m)
}

/// 從 view_matrix 萃取相機在世界座標的位置 (不是平移分量！t_w2c = -R * cam_pos)。
pub fn view_matrix_to_cam_pos(view_matrix: &[f32; 16]) -> [f32; 3] {
    // R_w2c (row-major)
    let r = [
        [view_matrix[0], view_matrix[4], view_matrix[8]],
        [view_matrix[1], view_matrix[5], view_matrix[9]],
        [view_matrix[2], view_matrix[6], view_matrix[10]],
    ];
    let t = [view_matrix[12], view_matrix[13], view_matrix[14]]; // t_w2c
    // cam_pos = -R^T * t_w2c (R 是正交矩陣，R^-1 = R^T)
    [
        -(r[0][0] * t[0] + r[1][0] * t[1] + r[2][0] * t[2]),
        -(r[0][1] * t[0] + r[1][1] * t[1] + r[2][1] * t[2]),
        -(r[0][2] * t[0] + r[1][2] * t[1] + r[2][2] * t[2]),
    ]
}

/// quaternion (w,x,y,z) -> 旋轉矩陣 R_w2c，row-major 3x3。
/// 標準 quaternion-to-matrix 公式，是 rot_to_quat (matrix_to_quaternion) 的反函式。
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

/// (quaternion, cam_pos) -> view_matrix，跟 load_traces_from_nerf_json 相同佈局。
/// 這是 view_matrix_to_quat + view_matrix_to_cam_pos 的反函式，
/// 給 viewport predictor 把「預測出來的未來 viewport」組回 view_matrix 用
/// (visibility.rs 的 frustum test 需要 view_matrix)。
pub fn quat_to_view_matrix(rotation: [f32; 4], cam_pos: [f32; 3]) -> [f32; 16] {
    let r = quat_to_rot_matrix(rotation); // R_w2c, row-major r[row][col]

    // t_w2c = -R_w2c * cam_pos
    let t = [
        -(r[0][0] * cam_pos[0] + r[0][1] * cam_pos[1] + r[0][2] * cam_pos[2]),
        -(r[1][0] * cam_pos[0] + r[1][1] * cam_pos[1] + r[1][2] * cam_pos[2]),
        -(r[2][0] * cam_pos[0] + r[2][1] * cam_pos[1] + r[2][2] * cam_pos[2]),
    ];

    // 組回跟 load_traces_from_nerf_json 一樣的 column-major 佈局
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
        // 單位旋轉 + 原點：view_matrix 應該就是單位矩陣 (平移為 0)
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
        // 一個任意旋轉 (繞 Y 軸 90 度) + 平移，走 quat -> view_matrix -> quat/pos 應該拿回原值
        let half = (std::f32::consts::FRAC_PI_2 / 2.0).sin();
        let cos_half = (std::f32::consts::FRAC_PI_2 / 2.0).cos();
        let q = [cos_half, 0.0, half, 0.0]; // 繞 Y 軸旋轉的四元數
        let pos = [1.5, -2.0, 3.25];

        let vm = quat_to_view_matrix(q, pos);
        let q2 = view_matrix_to_quat(&vm);
        let pos2 = view_matrix_to_cam_pos(&vm);

        // 四元數 q 和 -q 代表同一個旋轉，round-trip 後正負號可能翻轉，取絕對值比較
        let dot: f32 = q.iter().zip(q2.iter()).map(|(a, b)| a * b).sum();
        assert!(dot.abs() > 0.999, "quat round-trip mismatch: {:?} vs {:?}", q, q2);

        for i in 0..3 {
            assert!(approx_eq(pos[i], pos2[i], 1e-3), "pos[{}]: {} != {}", i, pos[i], pos2[i]);
        }
    }
}