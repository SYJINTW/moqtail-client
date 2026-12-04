"""python edge/test_screen_area.py (gaussian_splatting env, one GPU): the selector's screen-area projection against an
independent float64 EWA reference J R Sigma R^T J^T (+0.3 blur) and against the radii 3DGS's own rasteriser computes."""
import math
import numpy as np
import torch
import scheduler
from camera.cameras import MiniCam

W = H = 400
FOVX = 1.1
FOVY = 2 * math.atan(math.tan(FOVX / 2) * H / W)
FX, FY = 0.5 * W / math.tan(FOVX / 2), 0.5 * H / math.tan(FOVY / 2)
LX, LY = 1.3 * math.tan(FOVX / 2), 1.3 * math.tan(FOVY / 2)


def rotation(q):
    r, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y)],
                     [2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x)],
                     [2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y)]])


def random_case(seed, n=300):
    """A random camera (world-to-camera R, t) and n anisotropic Gaussians in front of it, partly off-axis."""
    rng = np.random.default_rng(seed)
    R = rotation(rng.normal(size=4))
    cam_pos = rng.normal(size=3) * 3
    t = -R @ cam_pos
    p_cam = np.column_stack([rng.uniform(-1.5, 1.5, n), rng.uniform(-1.5, 1.5, n), rng.uniform(1, 8, n)])
    p_cam[:, :2] *= p_cam[:, 2:3]
    xyz = (p_cam - t) @ R  # world = R^T (p_cam - t)
    scale = np.exp(rng.uniform(-4, -1, (n, 3)) + rng.normal(size=(n, 1)) * 0.5)  # anisotropic, mixed sizes
    quat = rng.normal(size=(n, 4))
    return R, t, xyz, scale, quat


def covariances(scale, quat):
    Rg = np.stack([rotation(q) for q in quat])
    return Rg @ (scale[:, :, None] ** 2 * np.eye(3)) @ Rg.transpose(0, 2, 1)


def reference(R, t, xyz, cov3):
    """-> sigma 2D (n, 2, 2) incl. the 0.3 blur, camera depth; float64, column-vector form, clamp as forward.cu."""
    p = xyz @ R.T + t
    z = p[:, 2]
    tx = np.clip(p[:, 0] / z, -LX, LX) * z
    ty = np.clip(p[:, 1] / z, -LY, LY) * z
    J = np.zeros((len(z), 2, 3))
    J[:, 0, 0], J[:, 0, 2] = FX / z, -FX * tx / z ** 2
    J[:, 1, 1], J[:, 1, 2] = FY / z, -FY * ty / z ** 2
    T = J @ R
    return T @ cov3 @ T.transpose(0, 2, 1) + 0.3 * np.eye(2), z


def minicam(R, t):
    return MiniCam(0, W, H, R.T, t, FOVX, FOVY)  # 3DGS convention: R argument = camera-to-world rotation


def scheduler_areas(R, t, xyz, cov3):
    cam = minicam(R, t)
    wv = cam.world_view_transform.cpu().double()
    c = lambda i, j: torch.tensor(cov3[:, i, j])
    return scheduler._screen_area(torch.tensor(xyz), wv[:3, :3].contiguous(), wv[3, :3].contiguous(), torch.ones(len(xyz), dtype=torch.float64),
                                  c(0, 0), c(0, 1), c(0, 2), c(1, 1), c(1, 2), c(2, 2), FX, FY, LX, LY, 1e18).numpy()


def test_area_matches_float64_reference():
    for seed in range(5):
        R, t, xyz, scale, quat = random_case(seed)
        cov3 = covariances(scale, quat)
        s2, _ = reference(R, t, xyz, cov3)
        ref = math.pi * np.sqrt(np.linalg.det(s2))
        ratio = scheduler_areas(R, t, xyz, cov3) / ref
        assert np.abs(ratio - 1).max() < 1e-6, (seed, ratio.min(), ratio.max())


def test_radius_matches_rasteriser():
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
    R, t, xyz, scale, quat = random_case(7)
    cam = minicam(R, t)
    s2, _ = reference(R, t, xyz, covariances(scale, quat))
    ref = np.ceil(3 * np.sqrt(np.linalg.eigvalsh(s2)[:, 1]))
    dev = 'cuda'
    f = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    ras = GaussianRasterizer(GaussianRasterizationSettings(
        H, W, math.tan(FOVX / 2), math.tan(FOVY / 2), torch.zeros(3, device=dev), 1.0, cam.world_view_transform, cam.full_proj_transform,
        0, cam.camera_center.to(dev), False, False, False))
    radii = ras(means3D=f(xyz), means2D=torch.zeros(len(xyz), 3, device=dev), opacities=torch.full((len(xyz), 1), 0.9, device=dev),
                   colors_precomp=torch.ones(len(xyz), 3, device=dev), scales=f(scale), rotations=f(quat / np.linalg.norm(quat, axis=1, keepdims=True)))[1]
    radii = radii.cpu().numpy().astype(np.float64)
    seen = radii > 0
    assert seen.sum() > 50, seen.sum()
    assert np.abs(radii[seen] - ref[seen]).max() <= 1, np.abs(radii[seen] - ref[seen]).max()


if __name__ == '__main__':
    test_area_matches_float64_reference()
    test_radius_matches_rasteriser()
    print('ok')
