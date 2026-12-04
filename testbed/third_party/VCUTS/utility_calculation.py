"""Tile-utility scoring for view-conditioned 3DGS streaming.

Sub-components:
  - Gaussian weights  : per-Gaussian saliency (volume, volume over d^2, screen area, …)
  - Tile aggregation  : W_k (weight sum/mean) and C_k (complexity) per tile
  - Utility scoring   : ranked (tile, lod) output consumed by the packing step

[TODO] OOP refactor and make this a class, so that future implementtation
of integrating this module into streaming testbed would be easier. 
Currently, the module is a collection of functions with no state.
(find, no need to be stateful, but a class would be more organized and easier to integrate)
"""

import math
import torch
import numpy as np
from pathlib import Path
import sys

WORKSPACE_ROOT = Path(__file__).resolve().parents[1] # [TODO] check if import path hack is okay
sys.path.insert(0, str(WORKSPACE_ROOT / "Frustum-for-3DGS"))
import visibility_AABB_pytorch
sys.path.insert(0, str(WORKSPACE_ROOT / "GGSP"))
import tiling


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

INVISIBLE_PRIORITY_EPS = 1e-2   # >0 to prevent invisible-tile starvation
DISTANCE_EPS = 1e-3

W_MODES = ("sum",)
                          # and is not a good idea for utility scoring
WEIGHT_MODES = ("volume", "volume_over_d2", "surface_area", "surface_area_px", "screen_area", "screen_area_over_d2", "random")
NORM_MODES = ("none", "max", "minmax", "log1p", "sum")

COMPLEXITY_KINDS = ("eigenentropy", "omnivariance", "voxel_entropy", "spectral_energy")
COMPLEXITY_SPARSE_GUARD = 20    # min GS for reliable covariance / voxel-entropy estimate
COMPLEXITY_SPECTRAL_FC  = 2.0   # frequency cutoff (cycles); N=8 → Nyquist ≈ 4√3 ≈ 6.9


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _t(x, device):
    """Cast x to float32 tensor on device (no-copy if already correct)."""
    return torch.as_tensor(x, dtype=torch.float32).to(device)


def _make_seg_ids(num_tiles, sizes, device):
    """Return (M_total,) tile-index tensor: tile k repeated sizes[k] times."""
    return torch.repeat_interleave(torch.arange(num_tiles, device=device), sizes)




def normalize_term(x, mode="none", eps=1e-12):
    """Normalize a 1-D tensor of nonneg scores. Modes: none | max | minmax | log1p | sum."""
    if mode == "none" or x is None:
        return x
    if mode not in NORM_MODES:
        raise ValueError(f"unknown norm mode '{mode}'; valid: {NORM_MODES}")
    if mode == "max":
        m = x.max()
        return x / m if m > 0 else x
    if mode == "minmax":
        lo, hi = x.min(), x.max()
        span = hi - lo
        return (x - lo) / span if span > eps else torch.zeros_like(x)
    if mode == "log1p":
        lx = torch.log1p(x)
        m = lx.max()
        return lx / m if m > 0 else lx
    if mode == "sum":
        s = x.sum()
        return x / s if s > 0 else x
    raise AssertionError("unreachable")


# ---------------------------------------------------------------------------
# Gaussian weights
# ---------------------------------------------------------------------------


def project_covariance_2d(xyz, scale_0, scale_1, scale_2,
                          rot_0, rot_1, rot_2, rot_3,
                          world_view, proj, img_w, img_h,
                          fov_x=None, fov_y=None, near_plane: float = 0.2):
    """Project 3D Gaussian covariances to screen space: Σ_2D = J·W·Σ_3D·W^T·J^T.

    Mirrors EWA splatting math in 3DGS forward.cu. Returns (det(Σ_2D), in_front)
    where in_front is True for Gaussians in front of the near plane.

    Precondition (2026-07-17, code review): rot_0..3/scale_0..2 must already be on
    `xyz`'s device/dtype. The old matmul path cast the stacked quaternion itself; the
    scalar-expanded path below no longer casts rot_*/scale_* internally, so a caller
    passing mismatched device/dtype gets a hard error here instead of silent correction.
    Every current caller pre-casts via `_t()`, so this is a documented precondition, not
    a live bug.
    """
    device = xyz.device
    dtype = xyz.dtype

    # perf 2026-07-17: cov3d = R·diag(s²)·R^T and JW = J·W_rot are fixed 3x3/2x3
    # shapes analytically expanded to scalar elementwise arithmetic instead of
    # batched matmul (cuBLAS small-N batched GEMM is launch/scheduling-bound at
    # N~6M, profiler showed this as the dominant CUDA cost; re-profile for a real
    # current speedup number instead of trusting one typed here). Verified
    # equivalent to the matmul form: 99.91%
    # of GS agree within 1% relative tolerance; residual is float32 catastrophic
    # cancellation in det=a*c-b*b for extreme-scale outlier Gaussians, present
    # at the same magnitude in the original matmul-chain formula too (checked
    # against a float64 reference) — not a rewrite-introduced instability.
    s0 = torch.exp(scale_0).to(device=device, dtype=dtype)
    s1 = torch.exp(scale_1).to(device=device, dtype=dtype)
    s2 = torch.exp(scale_2).to(device=device, dtype=dtype)
    d0, d1, d2 = s0 * s0, s1 * s1, s2 * s2

    qn = torch.sqrt(rot_0*rot_0 + rot_1*rot_1 + rot_2*rot_2 + rot_3*rot_3).clamp(min=1e-8)
    r, x, y, z = rot_0/qn, rot_1/qn, rot_2/qn, rot_3/qn

    R00 = 1 - 2*(y*y + z*z); R01 = 2*(x*y - r*z); R02 = 2*(x*z + r*y)
    R10 = 2*(x*y + r*z);     R11 = 1 - 2*(x*x + z*z); R12 = 2*(y*z - r*x)
    R20 = 2*(x*z - r*y);     R21 = 2*(y*z + r*x);     R22 = 1 - 2*(x*x + y*y)

    C00 = R00*R00*d0 + R01*R01*d1 + R02*R02*d2
    C01 = R00*R10*d0 + R01*R11*d1 + R02*R12*d2
    C02 = R00*R20*d0 + R01*R21*d1 + R02*R22*d2
    C11 = R10*R10*d0 + R11*R11*d1 + R12*R12*d2
    C12 = R10*R20*d0 + R11*R21*d1 + R12*R22*d2
    C22 = R20*R20*d0 + R21*R21*d1 + R22*R22*d2

    N = xyz.shape[0]
    p_view = torch.cat([xyz, torch.ones((N, 1), device=device, dtype=dtype)], dim=1) @ world_view
    # near_plane must be consistent: in_front and tz clamp must agree.
    # Clamping tz to near_plane while marking p_view[:,2] > near_plane as in_front
    # prevents the Jacobian blowup that occurs if tz → 0.
    in_front = p_view[:, 2] > near_plane
    tz = p_view[:, 2].clamp(min=near_plane)
    tx = p_view[:, 0]
    ty = p_view[:, 1]

    if fov_x is not None and fov_y is not None:
        focal_x = 0.5 * img_w / math.tan(0.5 * fov_x)
        focal_y = 0.5 * img_h / math.tan(0.5 * fov_y)
        tan_fovx = math.tan(0.5 * fov_x)
        tan_fovy = math.tan(0.5 * fov_y)
    else:
        focal_x = 0.5 * img_w * float(proj[0, 0].item())
        focal_y = 0.5 * img_h * float(proj[1, 1].item())
        tan_fovx = 1.0 / float(proj[0, 0].item())
        tan_fovy = 1.0 / float(proj[1, 1].item())

    # Clamp off-axis angle before computing J — mirrors forward.cu:82-87.
    tx = (tx / tz).clamp(-1.3 * tan_fovx, 1.3 * tan_fovx) * tz
    ty = (ty / tz).clamp(-1.3 * tan_fovy, 1.3 * tan_fovy) * tz

    J00 = focal_x / tz
    J02 = -focal_x * tx / (tz * tz)
    J11 = focal_y / tz
    J12 = -focal_y * ty / (tz * tz)

    # world_view is the transposed world-to-camera matrix (3DGS row-vector form); J·R_w2c needs R_w2c = its transpose
    Wv = world_view[:3, :3].T.to(device=device, dtype=dtype)
    W00, W01, W02 = Wv[0, 0], Wv[0, 1], Wv[0, 2]
    W10, W11, W12 = Wv[1, 0], Wv[1, 1], Wv[1, 2]
    W20, W21, W22 = Wv[2, 0], Wv[2, 1], Wv[2, 2]

    u0 = J00*W00 + J02*W20; u1 = J00*W01 + J02*W21; u2 = J00*W02 + J02*W22
    v0 = J11*W10 + J12*W20; v1 = J11*W11 + J12*W21; v2 = J11*W12 + J12*W22

    # 3DGS adds 0.3 px isotropic blur to avoid singular covariance.
    a = (u0*u0*C00 + u1*u1*C11 + u2*u2*C22
         + 2*u0*u1*C01 + 2*u0*u2*C02 + 2*u1*u2*C12) + 0.3
    b = (u0*v0*C00 + u1*v1*C11 + u2*v2*C22
         + (u0*v1 + u1*v0)*C01 + (u0*v2 + u2*v0)*C02 + (u1*v2 + u2*v1)*C12)
    c = (v0*v0*C00 + v1*v1*C11 + v2*v2*C22
         + 2*v0*v1*C01 + 2*v0*v2*C02 + 2*v1*v2*C12) + 0.3

    det = (a*c - b*b).clamp(min=0.0)
    return det, in_front


def compute_gaussian_weights_v2(weight_mode, *, opacity, scale_0, scale_1, scale_2,
                                xyz=None, cam_center=None,
                                rot_0=None, rot_1=None, rot_2=None, rot_3=None,
                                world_view=None, proj=None, img_w=None, img_h=None,
                                fov_x=None, fov_y=None, random_seed=42):
    """Per-Gaussian weight under one of the named WEIGHT_MODES.

    volume: sigmoid(o)·det(Σ)^0.5  |  volume_over_d2: volume/d²
    surface_area: sigmoid(o)·S, S = Knud Thomsen surface of the ellipsoid with semi-axes exp(scale_i) without the 4π factor
    (view-independent; Cauchy: mean projected area of a convex body = S/4; added 2026-11-09)
    surface_area_px: sigmoid(o)·π·S'·(f/z)², the mean over view directions of screen_area's term at the Gaussian's camera depth z
    (focal f in pixels as in project_covariance_2d), so it adds to screen_area in pixels²; mixed energy = α·screen_area + (1-α)·surface_area_px
    screen_area: sigmoid(o)·π·√det(Σ_2D)  |  screen_area_over_d2: screen_area/d²
    (Open item 4, 2026-07-14: explicit extra distance-decay stacked on screen_area, testing
    whether it's redundant -- screen_area's perspective projection already implicitly shrinks
    apparent area ∝1/d² via project_covariance_2d, this stacks a second, explicit /d² on top)
    random: U(0,1) seeded baseline
    """
    # perf 2026-07-02: opacity/scale arrive as plain numpy from PLY load and were cast via
    # torch.as_tensor() with no device, landing on CPU. Since project_covariance_2d (below)
    # derives its device from o_i.device, this silently ran the whole screen_area path (incl.
    # dragging the GPU-resident xyz tensor back to CPU) on CPU every call. Fixed: resolve
    # device from xyz/cam_center (always GPU tensors at every real call site) via _t().
    # Measured (chair 258k GS / bicycle 6.0M GS, single-camera median of 15 reps, RTX GPU):
    # chair 33.8ms(CPU) -> 9.0ms(GPU) [3.8x]; bicycle 888ms(CPU) -> 218ms(GPU) [4.1x]. Real,
    # measured win -- kept. Do not silently re-add a bare torch.as_tensor() without device in
    # this function again; if you do and it's NOT faster, revert and update this note instead.
    target_device = (xyz.device if isinstance(xyz, torch.Tensor)
                      else cam_center.device if isinstance(cam_center, torch.Tensor)
                      else "cpu")
    opacity = _t(opacity, target_device)
    scale_0 = _t(scale_0, target_device)
    scale_1 = _t(scale_1, target_device)
    scale_2 = _t(scale_2, target_device)
    o_i = torch.sigmoid(opacity)

    if weight_mode == "random":
        gen = torch.Generator(device=o_i.device)
        gen.manual_seed(random_seed)
        return torch.rand(len(o_i), generator=gen, device=o_i.device)

    # det(Σ_3D)^0.5 = exp(scale_0 + scale_1 + scale_2)
    vol = torch.exp(scale_0 + scale_1 + scale_2)

    if weight_mode == "volume":
        return o_i * vol

    if weight_mode == "surface_area":
        a, b, c = torch.exp(scale_0), torch.exp(scale_1), torch.exp(scale_2)
        p_ = 1.6075  # Knud Thomsen's approximation, relative error <= 1.061 %
        return o_i * (((a * b) ** p_ + (a * c) ** p_ + (b * c) ** p_) / 3) ** (1 / p_)

    if weight_mode == "surface_area_px":
        required = [xyz, world_view, proj, img_w, img_h]
        if any(r is None for r in required):
            raise ValueError("surface_area_px requires xyz, world_view, proj, img_w, img_h")
        dev = o_i.device
        a, b, c = torch.exp(scale_0), torch.exp(scale_1), torch.exp(scale_2)
        p_ = 1.6075
        surf = (((a * b) ** p_ + (a * c) ** p_ + (b * c) ** p_) / 3) ** (1 / p_)
        z = (torch.cat([_t(xyz, dev), torch.ones((len(o_i), 1), device=dev)], dim=1) @ _t(world_view, dev))[:, 2]
        if fov_x is not None and fov_y is not None:
            f = math.sqrt(0.5 * img_w / math.tan(0.5 * fov_x) * 0.5 * img_h / math.tan(0.5 * fov_y))
        else:
            f = math.sqrt(0.5 * img_w * float(proj[0, 0]) * 0.5 * img_h * float(proj[1, 1]))
        area = math.pi * surf * (f / z.clamp(min=0.2)) ** 2  # near_plane of project_covariance_2d
        area = torch.where(z > 0.2, area, torch.zeros_like(area))
        return o_i * area.clamp(max=float(img_w * img_h))

    if weight_mode == "volume_over_d2":
        if xyz is None or cam_center is None:
            raise ValueError("volume_over_d2 requires xyz and cam_center")
        d2 = ((_t(xyz, o_i.device) - _t(cam_center, o_i.device).unsqueeze(0)) ** 2).sum(dim=1).clamp(min=1e-6)
        return o_i * vol / d2

    if weight_mode in ("screen_area", "screen_area_over_d2"):
        required = [rot_0, rot_1, rot_2, rot_3, xyz, world_view, proj, img_w, img_h]
        if any(r is None for r in required):
            raise ValueError(f"{weight_mode} requires rot_0..rot_3, xyz, world_view, proj, img_w, img_h")
        dev = o_i.device
        det2d, in_front = project_covariance_2d(
            _t(xyz, dev), scale_0, scale_1, scale_2,
            _t(rot_0, dev), _t(rot_1, dev), _t(rot_2, dev), _t(rot_3, dev),
            _t(world_view, dev), _t(proj, dev), img_w, img_h, fov_x=fov_x, fov_y=fov_y,
        )
        area = math.pi * torch.sqrt(det2d.clamp(min=0.0))
        area = torch.where(in_front, area, torch.zeros_like(area))
        w = o_i * area.clamp(max=float(img_w * img_h))
        if weight_mode == "screen_area_over_d2":
            if cam_center is None:
                raise ValueError("screen_area_over_d2 requires cam_center")
            d2 = ((_t(xyz, dev) - _t(cam_center, dev).unsqueeze(0)) ** 2).sum(dim=1).clamp(min=1e-6)
            w = w / d2
        return w

    raise ValueError(f"unknown weight_mode '{weight_mode}'; valid: {WEIGHT_MODES}")


# ---------------------------------------------------------------------------
# Tile aggregation
# ---------------------------------------------------------------------------

def compute_tile_weights_and_counts(tile_index_offsets, tile_flat_indices, w_gi,
                                    w_norm="none", c_norm="max"):
    """Compute W_k (aggregate Gaussian weight, W_k = Σw) and N_k (GS count) for all tiles.

    W is normalized by w_norm before return.
    """
    num_tiles = len(tile_index_offsets) - 1
    sizes = tile_index_offsets[1:] - tile_index_offsets[:-1]
    N_k = sizes.float()

    W_k = torch.zeros(num_tiles, dtype=torch.float32, device=w_gi.device)
    if tile_flat_indices.numel() > 0:
        seg_ids = _make_seg_ids(num_tiles, sizes, w_gi.device)
        W_k.scatter_add_(0, seg_ids, w_gi[tile_flat_indices])

    return normalize_term(W_k, w_norm), N_k


def _voxelize(pts_n, w, seg_ids, num_tiles, voxel_n, device):
    """Scatter weighted GS positions into a (num_tiles, voxel_n³) occupancy grid."""
    N3 = voxel_n ** 3
    vox_ijk = (pts_n.clamp(0.0, 1.0 - 1e-6) * voxel_n).long()
    vox_flat = (vox_ijk[:, 0] * voxel_n * voxel_n
                + vox_ijk[:, 1] * voxel_n
                + vox_ijk[:, 2])
    occ = torch.zeros(num_tiles * N3, dtype=torch.float32, device=device)
    occ.scatter_add_(0, seg_ids * N3 + vox_flat, w)
    return occ.view(num_tiles, N3)

def compute_tile_complexity(c_kind, tile_index_offsets, tile_flat_indices,
                            w_gi, xyz, *, min_corners, max_corners,
                            sparse_guard=COMPLEXITY_SPARSE_GUARD, voxel_n=8):
    """Per-tile structural complexity descriptor (unnormalized; caller applies normalize_term).

    c_kind options:
      eigenentropy   : Shannon entropy of weighted-covariance eigenvalue distribution
      omnivariance   : geometric mean of eigenvalues = det(cov)^(1/3)
      voxel_entropy  : entropy of weighted voxel occupancy (voxel_n³ grid)
      spectral_energy: fraction of voxel-FFT power above COMPLEXITY_SPECTRAL_FC cycles
    Tiles with fewer than sparse_guard Gaussians get 0 (statistics unreliable).
    
    Experiment showed that C_k term is not very useful for utility scoring, but it is included here for completeness and future experimentation.
    """
    if c_kind not in COMPLEXITY_KINDS:
        raise ValueError(f"unknown c_kind '{c_kind}'; valid: {COMPLEXITY_KINDS}")

    num_tiles = len(tile_index_offsets) - 1
    device = w_gi.device
    sizes = tile_index_offsets[1:] - tile_index_offsets[:-1]
    out = torch.zeros(num_tiles, dtype=torch.float32, device=device)

    if tile_flat_indices.numel() == 0:
        return out

    seg_ids = _make_seg_ids(num_tiles, sizes, device)  # (M_total,)
    pts = xyz[tile_flat_indices]   # (M_total, 3)
    w   = w_gi[tile_flat_indices]  # (M_total,)

    lo = min_corners[seg_ids]  # (M_total, 3)
    hi = max_corners[seg_ids]  # (M_total, 3)
    pts_n = (pts - lo) / (hi - lo).clamp(min=1e-6)  # (M_total, 3) in [0,1]^3

    if c_kind in ("eigenentropy", "omnivariance"):
        wsum = torch.zeros(num_tiles, dtype=torch.float32, device=device)
        wsum.scatter_add_(0, seg_ids, w)

        mu = torch.zeros(num_tiles, 3, dtype=torch.float32, device=device)
        for d in range(3):
            mu[:, d].scatter_add_(0, seg_ids, w * pts_n[:, d])
        mu = mu / wsum.unsqueeze(1).clamp(min=1e-12)

        diff = pts_n - mu[seg_ids]
        M_total = tile_flat_indices.numel()
        w_outer = w.unsqueeze(1).unsqueeze(2) * diff.unsqueeze(2) * diff.unsqueeze(1)
        M_cov = torch.zeros(num_tiles, 9, dtype=torch.float32, device=device)
        M_cov.scatter_add_(0, seg_ids.unsqueeze(1).expand(-1, 9), w_outer.view(M_total, 9))
        M_cov = M_cov.view(num_tiles, 3, 3) / wsum.view(num_tiles, 1, 1).clamp(1e-12)

        lam = torch.linalg.eigvalsh(M_cov).clamp(min=0.0)  # (N, 3) ascending
        lsum = lam.sum(dim=1)
        valid = (sizes >= sparse_guard) & (lsum > 1e-12)

        if c_kind == "eigenentropy":
            lam_n = (lam / lsum.unsqueeze(1).clamp(1e-12)).clamp(min=1e-12)
            out[valid] = -(lam_n * lam_n.log()).sum(dim=1)[valid]
        else:
            out[valid] = lam.prod(dim=1).clamp(min=0.0)[valid] ** (1.0 / 3.0)

    if c_kind in ("voxel_entropy", "spectral_energy"):
        occ = _voxelize(pts_n, w, seg_ids, num_tiles, voxel_n, device)  # (num_tiles, N³)
        dense = sizes >= sparse_guard

        if c_kind == "voxel_entropy":
            p = occ / occ.sum(dim=1, keepdim=True).clamp(min=1e-12)
            log_p = torch.where(p > 0, p.log(), torch.zeros_like(p))
            out[dense] = -(p * log_p).sum(dim=1)[dense]

        else:
            F = torch.fft.fftn(occ.view(num_tiles, voxel_n, voxel_n, voxel_n),
                               dim=(-3, -2, -1))                           # complex
            power = F.real ** 2 + F.imag ** 2                             # |F|²

            freq = torch.fft.fftfreq(voxel_n, device=device) * voxel_n   # (N,)
            fx, fy, fz = torch.meshgrid(freq, freq, freq, indexing="ij")  # (N, N, N)
            high_mask = ((fx**2 + fy**2 + fz**2).sqrt() > COMPLEXITY_SPECTRAL_FC).unsqueeze(0)

            total = power.sum(dim=(-3, -2, -1))                           # (num_tiles,)
            out[dense] = (power * high_mask).sum(dim=(-3, -2, -1))[dense] / total[dense].clamp(1e-12)

    return out


# ---------------------------------------------------------------------------
# Utility scoring
# ---------------------------------------------------------------------------

def calculate_distances(tile_centers_tensor, cam_center_tensor):
    """Euclidean distance from cam_center to each tile center."""
    return torch.norm(tile_centers_tensor - cam_center_tensor.unsqueeze(0), dim=1)


def calculate_utility_param(
    visibility_mask_tensor,
    tile_distances_tensor,
    num_of_level,
    weight_sum_tensor=None,
    complexity_tensor=None,
    include_lod=True,
    include_v=True,
    include_d=True,
    include_w=False,
    include_c=False,
    beta=10.0,
):
    """Compute raw per-tile utility scores U(k) = [v_k] [/d_k] [·W_k] [·C_k].

    Each factor is an independent flag (include_v / include_d / include_w /
    include_c), so a scheme can include or ablate any term without touching the
    others. Returns ndarray shape (N_tiles,) of unsorted raw scores. Sorting and
    LOD expansion are handled by _sort_tiles in test_utility_inmem.py.

    Note: num_of_level, include_lod, beta are unused and will be removed in a
    follow-up cleanup once callers are updated.
    """
    if include_w and weight_sum_tensor is None:
        raise ValueError("weight_sum_tensor required when include_w=True")
    if include_c and complexity_tensor is None:
        raise ValueError("complexity_tensor required when include_c=True")

    scores = torch.ones_like(tile_distances_tensor)
    if include_v:
        scores = scores * torch.where(visibility_mask_tensor, 1.0, INVISIBLE_PRIORITY_EPS)
    if include_w:
        scores = scores * weight_sum_tensor
    if include_c:
        scores = scores * complexity_tensor
    if include_d: 
        scores = scores / (tile_distances_tensor + DISTANCE_EPS)
        # division by distance is last to avoid underflow
        
    return scores.cpu().numpy()
