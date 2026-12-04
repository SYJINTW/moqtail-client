"""Tile-in-view test without a far plane: a box is out of view only if all 8 corners lie outside one side of the view
(near plane, left, right, top, bottom). Replaces VCUTS's test (Frustum-for-3DGS/visibility_AABB_pytorch.py
batched_check_tiles_visible) on the large scenes, which (1) drops everything past the camera's far plane at 100 units
(camera/cameras.py zfar) and (2) counts a box as visible only if one of its corners is inside the view, so a big box
crossing the view with all corners outside is missed (output/GS-MoQ_Nov_results/2026-11-02_large_scene_prep/README.md).
The 3DGS rasterizer has no far plane either (it culls only Gaussians in front of the near plane).
Separating-plane test against the 5 planes: never misses a box that is in view; a box near a corner of the view
can count as visible although it is just outside (standard conservative frustum culling).
Same signature as VCUTS's: (N, 3) min / max corners, a MiniCam -> (N,) bool.
"""
import math

import torch


def corners_in_view_frame(min_corners, max_corners, cam, device):
    """The boxes' 8 corners in the camera's frame, (N, 8) each: x right, y, z along the view direction."""
    mn, mx = min_corners.to(device).float(), max_corners.to(device).float()
    c = torch.stack([torch.stack([(mn, mx)[i][:, 0], (mn, mx)[j][:, 1], (mn, mx)[k][:, 2]], -1)
                     for i in (0, 1) for j in (0, 1) for k in (0, 1)], 1)  # (N, 8, 3)
    wv = cam.world_view_transform.to(device).float()  # row-vector convention: p_view = [p, 1] @ wv; camera looks along +z
    p = c @ wv[:3, :3] + wv[3, :3]
    return p[..., 0], p[..., 1], p[..., 2]


MARGINS = ['m_right', 'm_left', 'm_bottom', 'm_top', 'm_front']  # view_margins' columns, as model inputs (gsmoq-rank MARGINS)


def view_margins(min_corners: torch.Tensor, max_corners: torch.Tensor, cam, device='cuda') -> torch.Tensor:
    """How far each box reaches inside each side of the view, in degrees, (N, 5): right, left, +y (the image's bottom), -y (its top), front.
    Per side the largest angle, over the 8 corners, between the direction to the corner and that side's plane, positive
    inside; a box is out of view by tiles_in_view exactly when one of the 5 is negative (up to the near distance). The
    continuous form of that test, for a model that is to learn what is in view (data/train_tile_model.py)."""
    x, y, z = corners_in_view_frame(min_corners, max_corners, cam, device)
    r = torch.sqrt(x * x + y * y + z * z).clamp_min(1e-12)
    hx, hy = 0.5 * cam.FoVx, 0.5 * cam.FoVy
    inside = [(z * math.sin(hx) - x * math.cos(hx)) / r, (z * math.sin(hx) + x * math.cos(hx)) / r,
              (z * math.sin(hy) - y * math.cos(hy)) / r, (z * math.sin(hy) + y * math.cos(hy)) / r, z / r]
    return torch.rad2deg(torch.asin(torch.stack([s.max(1).values for s in inside], 1).clamp(-1, 1)))


def tiles_in_view(min_corners: torch.Tensor, max_corners: torch.Tensor, cam, device='cuda') -> torch.Tensor:
    x, y, z = corners_in_view_frame(min_corners, max_corners, cam, device)
    tx, ty = math.tan(0.5 * cam.FoVx), math.tan(0.5 * cam.FoVy)
    out = ((z < cam.znear).all(1) | (x > z * tx).all(1) | (-x > z * tx).all(1)
           | (y > z * ty).all(1) | (-y > z * ty).all(1))
    return ~out
