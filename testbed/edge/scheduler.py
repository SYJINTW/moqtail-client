"""VCUTS scheduler sidecar for the edge (spec: cs5262_tile_quic/dlapisgs-utility/.claude/spec_vcuts_moq.md, section 4).

The server-ranked sender (moqtail-client origin-edge -c edge) calls it once per tick per subscriber over a Unix socket.
  on connect, the edge sends the request layout version u32 (REQUEST_VERSION) and its request size u32 (104 or 112; the scheduler asserts both match, size = --bw-in-request), then the scheduler sends: n_tiles u32, (n_tiles + 1) x u64 index_offsets
  request  (104 B, little endian): sid u32, t_client_s f64, bytes_rx u64, c2w 16 x f32 (NeRF convention, row major), fov_x f32,
             coded_bytes u64 (payload bytes the edge sent for the previous reply's Gaussians; 0 with codec raw, then wire = row bytes + 4),
             loop_s f64 (smallest round trip server -> relay -> viewer over the last 10 s, from QUIC: what the server sent within
             it is still on its way to the viewer or its byte count on its way back, not a queue);
           with --bw-in-request (edge --bw-source client|relay) 112 B: then bw_est f64 (bytes/s: the client's estimate from its pose
             track, or the relay's QUIC rate toward the viewer; the edge sends QUIC's initial rate until the first one arrives)
           c2w is the pose to rank at: the viewer's latest, or the edge's viewport prediction (origin-edge --predict-base-s + measured round trips)
           then, every request, the client buffer report (the viewer's pose objects, accumulated by the edge since its last tick):
             full u32 (1 = the viewer's buffer is at 95 % of its limit), n u32, n x u32 tiles the viewer evicted
             (plan(): their Gaussians count as not sent, stay out for --buffer-horizon-s; while full only Gaussians in view are sent)
  response: n u32, n x u32 flat positions to send, in send order; m u32, m x u32 tiles visible now (for prefetch)
Flat position p = index_offsets[k] + j addresses row j of tile k's PLY (data/make_tile_tracks.py).

Runs in the gaussian_splatting env (python 3.7, torch, lightgbm):
  python edge/scheduler.py --catalog data/bicycle_equal_count --policy global --socket /tmp/vcuts.sock --log-dir <run>/scheduler
  python edge/scheduler.py --catalog data/bicycle_equal_count --selftest      # weights vs VCUTS code, timing per policy
"""
import argparse
import json
import math
import os
import queue
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import joblib
import numpy as np
import torch

U = Path(__file__).resolve().parents[1] / 'third_party' / 'VCUTS'
sys.path.insert(0, str(U))
from ml.features import build_group_a, load_feature_cache  # noqa: E402  (also puts Frustum-for-3DGS on sys.path)
from ml.predict import exp_clipped  # noqa: E402
import io_3dgs  # noqa: E402
from ply_io import ply_columns  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'config'))
from cfg import CFG  # noqa: E402  (config/gsmoqt.yaml)
import selection_core as sc  # noqa: E402
import utility_calculation as uc  # noqa: E402
from visibility import tiles_in_view  # noqa: E402  (edge/visibility.py: no far plane, box-vs-view-side test)
from camera.cameras import MiniCam  # noqa: E402
from camera.blender_camera import fov2focal, focal2fov  # noqa: E402

DEV = 'cuda'
REQUEST_VERSION = 3  # moqtail-client origin-edge edge.rs REQUEST_VERSION: bump both on any change of the request layout
HANDSHAKE_S = 10  # an edge sends its 8-byte handshake at once on connect
REQ = struct.Struct('<IdQ16ffQd')
REQ_BW = struct.Struct('<IdQ16ffQdd')  # --bw-in-request
# Per-tick stages logged in ticks_<sid>.csv (ms). 'model' is 0 when the tile model ran for the whole batch: that
# time is model_ms in batches_<socket>.csv. Packing Gaussians into objects happens in the edge (Rust), not here.
STAGES = ('visibility', 'weights', 'model', 'ranking', 'select')
POLICIES = ('global', 'progressive', 'tile_partial', 'vd_lod', 'moqsplat')
LEXI = ('tile_partial', 'vd_lod', 'moqsplat')  # tile rank first, then a within-tile order


@torch.jit.script
def _screen_area(xyz: torch.Tensor, W: torch.Tensor, t: torch.Tensor, sig_o: torch.Tensor,
                 c00: torch.Tensor, c01: torch.Tensor, c02: torch.Tensor, c11: torch.Tensor, c12: torch.Tensor,
                 c22: torch.Tensor, fx: float, fy: float, lx: float, ly: float, max_area: float) -> torch.Tensor:
    """Fused (TorchScript) form of utility_calculation.project_covariance_2d + the screen_area weight."""
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    px = x * W[0, 0] + y * W[1, 0] + z * W[2, 0] + t[0]
    py = x * W[0, 1] + y * W[1, 1] + z * W[2, 1] + t[1]
    pz = x * W[0, 2] + y * W[1, 2] + z * W[2, 2] + t[2]
    tz = pz.clamp(min=0.2)
    tx = (px / tz).clamp(-lx, lx) * tz
    ty = (py / tz).clamp(-ly, ly) * tz
    j00 = fx / tz
    j02 = -fx * tx / (tz * tz)
    j11 = fy / tz
    j12 = -fy * ty / (tz * tz)
    # W = world_view[:3, :3] is the transposed world-to-camera rotation (row-vector form): J R_w2c reads W by columns
    u0 = j00 * W[0, 0] + j02 * W[0, 2]
    u1 = j00 * W[1, 0] + j02 * W[1, 2]
    u2 = j00 * W[2, 0] + j02 * W[2, 2]
    v0 = j11 * W[0, 1] + j12 * W[0, 2]
    v1 = j11 * W[1, 1] + j12 * W[1, 2]
    v2 = j11 * W[2, 1] + j12 * W[2, 2]
    a = u0 * u0 * c00 + u1 * u1 * c11 + u2 * u2 * c22 + 2 * (u0 * u1 * c01 + u0 * u2 * c02 + u1 * u2 * c12) + 0.3
    b = u0 * v0 * c00 + u1 * v1 * c11 + u2 * v2 * c22 + (u0 * v1 + u1 * v0) * c01 + (u0 * v2 + u2 * v0) * c02 \
        + (u1 * v2 + u2 * v1) * c12
    c = v0 * v0 * c00 + v1 * v1 * c11 + v2 * v2 * c22 + 2 * (v0 * v1 * c01 + v0 * v2 * c02 + v1 * v2 * c12) + 0.3
    area = 3.141592653589793 * torch.sqrt((a * c - b * b).clamp(min=0.0))
    return torch.where(pz > 0.2, sig_o * area.clamp(max=max_area), torch.zeros_like(area))


def gaussian_cov_surface(log_scale, rot):
    """(3D covariance entries {(i, j): ...}, squared scales, ellipsoid surface) per Gaussian from its 3 log scales and its 4 raw
    rotation components (tensors on one device). Covariance R diag(s^2) R^T, computed once (utility_calculation.project_covariance_2d
    recomputes it per call). Surface: Knud Thomsen (p = 1.6075, <= 1.061 % error), semi-axes exp(scale_i), no 4 pi factor, as VCUTS
    utility_calculation.py 'surface_area'; opacity^P x this = the surface-area energy."""
    s = [torch.exp(x) ** 2 for x in log_scale]
    qn = torch.sqrt(sum(x * x for x in rot)).clamp(min=1e-8)
    r, x, y, z = (v / qn for v in rot)
    R = [[1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y)],
         [2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x)],
         [2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y)]]
    cov = {(i, j): sum(R[i][a] * R[j][a] * s[a] for a in range(3)) for i in range(3) for j in range(i, 3)}
    ab, ac, bc = (torch.sqrt(s[i] * s[j]) ** 1.6075 for i, j in ((0, 1), (0, 2), (1, 2)))
    return cov, s, ((ab + ac + bc) / 3) ** (1 / 1.6075)


def default_model_dir(cj: dict) -> Path:
    """Server tile quality model of a catalog (its model_dir: the per-scene model of the equal-count tiling, all 8 scenes),
    retrained on energy (tile_model_energy next to it) when weights.opacity_power != 1."""
    if not cj.get('model_dir'):
        raise ValueError(f'catalog of {cj["scene"]} names no tile quality model (model_dir): not an equal-count catalog')
    md = Path(cj['model_dir'])
    return md.with_name('tile_model_energy') if CFG['weights']['opacity_power'] != 1 else md


class Scene:
    def __init__(self, catalog: Path, model_dir: Path, w: int, h: int, vis_box: str = 'cell'):
        cj = json.loads((catalog / 'catalog.json').read_text())
        c = np.load(catalog / 'catalog.npz')
        self.w, self.h = w, h
        self.off_np = c['index_offsets'].astype(np.int64)
        flat = c['flat_indices'].astype(np.int64)
        self.n_tiles = len(self.off_np) - 1
        self.n_gs = np.diff(self.off_np).astype(np.float32)
        self.row_bytes = cj['row_bytes']
        # only the 11 properties the selector uses (positions, opacity, scales, rotations), not the colour coefficients
        d = ply_columns(cj['source_ply'], ['x', 'y', 'z', 'opacity', *(f'scale_{i}' for i in range(3)), *(f'rot_{i}' for i in range(4))], flat)

        def g(name):  # attribute in flat (tile-contiguous) order, on GPU
            return torch.tensor(d[name], dtype=torch.float32, device=DEV)

        self.xyz = torch.stack([g('x'), g('y'), g('z')], 1)
        self.sig_o = torch.sigmoid(g('opacity'))
        self.P = CFG['weights']['opacity_power']  # Gaussian energy = opacity^P x ...
        self.sig_e = self.sig_o ** self.P
        self.cov, s, surf = gaussian_cov_surface([g(f'scale_{i}') for i in range(3)], [g(f'rot_{i}') for i in range(4)])
        # view-independent energy opacity^P x volume or x ellipsoid surface (--weight volume | surface_area): self.vi;
        # None = opacity^P x screen area at the pose.
        self.vol = self.sig_e * torch.sqrt(s[0] * s[1] * s[2])
        self.surf = self.sig_e * surf
        del surf
        self.vi = None
        del s
        self.tile_of = torch.repeat_interleave(torch.arange(self.n_tiles, device=DEV),
                                               torch.tensor(np.diff(self.off_np), device=DEV))
        off = torch.tensor(self.off_np, device=DEV)
        self.lengths = torch.tensor(np.diff(self.off_np), device=DEV)
        self.local = torch.arange(len(flat), device=DEV) - off[self.tile_of]
        self.mins = torch.tensor(c['min_corners'], dtype=torch.float32, device=DEV)
        self.maxs = torch.tensor(c['max_corners'], dtype=torch.float32, device=DEV)
        self.emins = torch.tensor(c['min_enlarged'], dtype=torch.float32, device=DEV)
        self.emaxs = torch.tensor(c['max_enlarged'], dtype=torch.float32, device=DEV)
        # boxes of the tile-in-view test (--visibility-box): cell = the tiling cells (the tight test) beside the enlarged
        # boxes of the out-of-view ranking, as up to 2026-11-25; extent = the union of each tile's primitives' own boxes for
        # every test. Centres and distances stay the cells'.
        self.vmins, self.vmaxs = self.mins, self.maxs
        if vis_box == 'extent':
            self.vmins = torch.tensor(cj['tile_min_extent'], dtype=torch.float32, device=DEV)
            self.vmaxs = torch.tensor(cj['tile_max_extent'], dtype=torch.float32, device=DEV)
            assert len(self.vmins) == len(self.mins) == len(self.vmaxs), f'{catalog}: extent boxes for another tiling'
            self.emins, self.emaxs = self.vmins, self.vmaxs
        self.centers_np = ((c['min_corners'] + c['max_corners']) / 2).astype(np.float32)
        self.centers = torch.tensor(self.centers_np, device=DEV)
        self.diag = float(np.linalg.norm(c['max_corners'].max(0) - c['min_corners'].min(0)))
        # the tile-in-view test of edge/visibility.py (separating planes) for every use (ML input v_k, LTS score, in-view mask)
        self.vis_test = lambda mn, mx, cam: tiles_in_view(mn, mx, cam, device=DEV)
        self.model = joblib.load(model_dir / 'lgbm.pkl')
        # the pickle carries its training n_jobs (16), which overrides OMP_NUM_THREADS; predict on the process's thread cap
        # (n_jobs=1 is 3x slower; GS-MOQT_archive/output/checks/2026-11-16_selector_spin)
        self.model.set_params(n_jobs=int(os.environ.get('OMP_NUM_THREADS', 4)))
        mj = model_dir / 'model.json'
        self.scale_free = mj.exists() and json.loads(mj.read_text())['kind'] == 'scale_free'
        if self.scale_free:  # large-scene per-scene model
            m = json.loads(mj.read_text())
            assert m['n_tiles'] == self.n_tiles, (m['n_tiles'], self.n_tiles)
            self.cols = m['cols']
            # W_k input: opacity^P x screen area for models trained on energy (model.json 'weight': 'energy'), else opacity^1
            self.model_energy = m.get('weight') == 'energy'
            assert not self.model_energy or m['opacity_power'] == self.P, (m['opacity_power'], self.P)
            import pandas as pd
            self.tstat = pd.read_csv(model_dir / 'tile_static.csv')
        else:
            self.static = load_feature_cache(model_dir / 'feature_cache.npz', self.off_np)
            names = json.loads((model_dir / 'feature_names.json').read_text())
            from ml.features import GROUP_A_NAMES, GROUP_C_NAMES
            col = {n: i for i, n in enumerate(GROUP_A_NAMES + GROUP_C_NAMES)}
            self.feat_idx = [col[n] for n in names]
        self.n_total = len(flat)

    def camera(self, c2w: np.ndarray, fov_x: float) -> MiniCam:
        """Same construction as Frustum-for-3DGS camera.blender_camera.readCamerasFromTransforms (what VCUTS trains on)."""
        c2w = c2w.astype(np.float64).copy()
        c2w[:3, 1:3] *= -1
        w2c = np.linalg.inv(c2w)
        fov_y = focal2fov(fov2focal(fov_x, self.w), self.h)
        return MiniCam(0, self.w, self.h, np.transpose(w2c[:3, :3]), w2c[:3, 3], fov_x, fov_y)

    def screen_area(self, cam: MiniCam, energy: bool = False) -> torch.Tensor:
        """w_i = sigmoid(o)·π·sqrt(det Σ_2D), = utility_calculation.compute_gaussian_weights_v2('screen_area').
        energy=True: sigmoid(o)^P instead of sigmoid(o) (the ordering weight; the tile model's W_k input stays energy=False)."""
        wv = cam.world_view_transform
        fx, fy = 0.5 * self.w / math.tan(0.5 * cam.FoVx), 0.5 * self.h / math.tan(0.5 * cam.FoVy)
        lx, ly = 1.3 * math.tan(0.5 * cam.FoVx), 1.3 * math.tan(0.5 * cam.FoVy)
        C = self.cov
        return _screen_area(self.xyz, wv[:3, :3].contiguous(), wv[3, :3].contiguous(), self.sig_e if energy else self.sig_o,
                            C[(0, 0)], C[(0, 1)], C[(0, 2)], C[(1, 1)], C[(1, 2)], C[(2, 2)],
                            fx, fy, lx, ly, float(self.w * self.h))

    def features(self, cam: MiniCam) -> np.ndarray:
        """Model input rows (one per tile) for this camera, as in ml.features.build_feature_matrix."""
        vis_train = self.vis_test(self.vmins, self.vmaxs, cam)
        dist = uc.calculate_distances(self.centers, cam.camera_center.to(DEV))
        wv = cam.world_view_transform.cpu().numpy()
        if self.scale_free:
            return self.features_scale_free(cam, vis_train, dist.reshape(-1).cpu().numpy().astype(np.float64), wv)
        a = build_group_a(cam.camera_center.cpu().numpy(), wv[:3, 2], float(cam.FoVx), float(cam.FoVy),
                          self.centers_np, self.n_gs, dist.cpu().numpy(), vis_train.float().cpu().numpy())
        return np.hstack([a, self.static])[:, self.feat_idx].astype(np.float32)

    def features_scale_free(self, cam, vis, d, wv) -> np.ndarray:
        """The 17 scale-free columns (VCUTS experiments/1027 export_cross_scene.runtime_cols, as in
        data/tile_model_eval.py); rows with W_k = 0 are NaN (q̂ = 0)."""
        Wk = torch.segment_reduce(self.screen_area(cam, energy=self.model_energy), 'sum', lengths=self.lengths).double().cpu().numpy()
        N = self.n_gs.astype(np.float64)
        to = self.centers_np.astype(np.float64) - cam.camera_center.cpu().numpy()
        fwd = wv[:3, 2] / np.linalg.norm(wv[:3, 2])
        f = {'v_k': vis.float().cpu().numpy(), 'cos_cam_tile': (to / np.maximum(d[:, None], 1e-12)) @ fwd}
        m = Wk > 0
        with np.errstate(divide='ignore', invalid='ignore'):
            f['f_lWs'] = np.log(Wk / Wk[m].sum())
            f['f_lNs'] = np.log(np.maximum(N, 1) / N[m].sum())
            wn = np.log(Wk / np.maximum(N, 1))
            f['f_lWN'] = wn - wn[m].mean()
            f['f_ld'] = np.log(np.maximum(d, 1e-9) / np.median(d[m]))
        for j in range(3):
            sj = self.tstat[f'scale_{j}_mean'].values
            f[f'f_s{j}'] = sj - sj[m].mean()
        X = np.column_stack([f[c] if c in f else self.tstat[c].values for c in self.cols]).astype(np.float32)
        X[~m] = np.nan
        return X

    def q_hat(self, X: np.ndarray) -> np.ndarray:
        """q̂ for stacked feature rows (any number of cameras x tiles): one model call."""
        if self.scale_free:  # model target: log share of q; rows with W_k = 0 (NaN) get 0
            q = np.zeros(len(X))
            m = ~np.isnan(X[:, 0])
            q[m] = np.exp(self.model.predict(X[m]).astype(np.float64))
            return q
        return exp_clipped(self.model.predict(X).astype(np.float64))

    def vd_score(self, cam: MiniCam, vis=None) -> tuple:
        """LTS's tile order (Sun et al. 2025 §4.1: only visible tiles, closer tile centres first), as score = V_k / d_k^2 with
        V_k = 1 iff the tile's in-view box (vmins) overlaps the view (the test of the tile quality model's v_k, the buffer and whole-tile requests), no
        per-byte term. Returns (score, tile ids in send order: by score, nearest first within a score, so the out-of-view
        tiles, all 0, follow nearest first). Rust twin: tile_model.rs VisibilityDistance::rank."""
        vis = (self.vis_test(self.vmins, self.vmaxs, cam) if vis is None else vis).cpu().numpy()
        d = uc.calculate_distances(self.centers, cam.camera_center.to(DEV)).reshape(-1).cpu().numpy().astype(np.float32)
        score = vis.astype(np.float32) / np.maximum(d, np.float32(1e-3)) ** 2
        return score, np.lexsort((d, -score)).astype(np.int64)

    def vd_lod_tile_order(self, cam: MiniCam) -> np.ndarray:
        """Tile ids in send order of the tile-based ranking (vd_score)."""
        return self.vd_score(cam)[1]

    def keys(self, policy: str, gamma: float, cam: MiniCam, q=None, st=None, sent=None, need=None, in_view_only=False) -> (torch.Tensor, torch.Tensor):
        """Send key per Gaussian (-inf = never this tick) and the visible-tile mask. st: if a dict, filled with
        per-stage times in ms (visibility, weights, model, ranking), with a GPU sync after each stage.
        sent, need (plan() passes both): Gaussians already sent and how many this tick sends; then only the tiles that
        hold the first `need` unsent Gaussians of a tile-by-tile order are sorted (same send order as sorting all; a
        full sort of Campus's 56 M Gaussians took 60 ms per viewer). None: every Gaussian gets its key.
        in_view_only (the viewer reports its buffer full): only Gaussians of tiles in view at this pose get a key, tested on the
        tiles' in-view boxes (vmins: the boxes the client buffer scores tiles with, as visibility.box names them); the visible-tile mask returned is
        then that of the same boxes."""
        assert (sent is None) == (need is None), 'sent and need go together'
        lap = _Lap(st)
        # vd_lod: the visibility of vd_score itself (the in-view boxes), so the order and the visible group are the client's
        tight = in_view_only or policy == 'vd_lod'
        vis = self.vis_test(self.vmins, self.vmaxs, cam) if tight else self.vis_test(self.emins, self.emaxs, cam)
        vis_g = vis[self.tile_of]
        dist = uc.calculate_distances(self.centers, cam.camera_center.to(DEV))
        lap('visibility')
        if policy == 'vd_lod':  # file order inside a tile, whatever --weight says
            w = None
        elif policy == 'tile_partial':  # VCUTS as published: opacity^1 x screen area at the pose, whatever --weight says
            w = self.screen_area(cam)
        else:  # --weight (S.vi) is peer-to-peer's choice; default opacity^P x screen area at the pose
            w = self.vi if self.vi is not None else self.screen_area(cam, energy=True)
        lap('weights')
        if policy in ('global', 'tile_partial') and q is None:
            q = self.q_hat(self.features(cam))
        lap('model')
        if policy == 'global':
            Wk = torch.segment_reduce(w, 'sum', lengths=self.lengths)  # tiles are contiguous in flat order
            ratio = torch.tensor(q, device=DEV, dtype=torch.float32) / Wk.clamp(min=1e-30)
            if gamma != 1.0:
                ratio = ratio ** gamma
            key = (ratio[self.tile_of] * w).double()
        elif policy == 'progressive':
            key = w.double()
        else:
            if policy == 'tile_partial':
                score = q
            elif policy == 'vd_lod':
                score, order = self.vd_score(cam, vis)  # LTS: score order, no per-byte term
            else:  # moqsplat: W_d·max(0, 1 − min(D, D_max)/D_max) + W_a·max(0, cos θ)
                to = self.centers - cam.camera_center.to(DEV)[None]
                cos = (to / to.norm(dim=1, keepdim=True).clamp(min=1e-9)) @ cam.world_view_transform[:3, 2]
                d = dist.reshape(-1)
                score = (0.5 * (1 - d.clamp(max=self.diag) / self.diag).clamp(min=0) + 0.5 * cos.clamp(min=0)).cpu().numpy()
            if policy == 'moqsplat':
                order = np.argsort(-score, kind='stable')
            elif policy == 'tile_partial':  # VCUTS: score per byte (sort_tiles 'marginal')
                order = sc.sort_tiles(np.where(np.isfinite(score), score, -np.inf), self.n_gs, self.row_bytes,
                                      'marginal')[:, 0].astype(np.int64)
            rank = torch.empty(self.n_tiles, dtype=torch.int64, device=DEV)
            rank[torch.tensor(order, device=DEV)] = torch.arange(self.n_tiles, device=DEV)
            # tile rank first, then file order (vd_lod) or w_i descending: exact positions, key = -position (float64)
            avail = vis_g if sent is None else vis_g & ~sent
            pos = self._lex_positions(rank, None if policy == 'vd_lod' else w, avail, need)
            key = torch.where(pos >= 0, -pos.double(), torch.tensor(-math.inf, device=DEV, dtype=torch.float64))
        # Out-of-view tiles are sent too, after every visible Gaussian:
        # nearest tile first, Gaussians in the same within-tile order (w descending, file order without w), exactly:
        # key = low - 1 - position among out-of-view Gaussians, all below the lowest visible key.
        oov = ~vis_g if sent is None else ~vis_g & ~sent
        left = None if need is None else need - int((vis_g & ~sent).sum())  # out-of-view Gaussians needed this tick
        if bool(oov.any()) and (left is None or left > 0) and not in_view_only:
            fin = vis_g & torch.isfinite(key)
            low = key[fin].min() if bool(fin.any()) else torch.tensor(0.0, device=DEV, dtype=torch.float64)
            near = torch.empty(self.n_tiles, dtype=torch.int64, device=DEV)
            near[torch.argsort(dist.reshape(-1))] = torch.arange(self.n_tiles, device=DEV)
            po = self._lex_positions(near, w, oov, left)
            key = torch.where(vis_g, key, torch.where(po >= 0, low - 1 - po.double(),
                                                      torch.tensor(-math.inf, device=DEV, dtype=torch.float64)))
        else:
            key = torch.where(vis_g, key, torch.tensor(-math.inf, device=DEV, dtype=torch.float64))
        lap('ranking')
        return key, vis


def _lex_positions(self, tile_pos: torch.Tensor, w, mask: torch.Tensor, need=None) -> torch.Tensor:
    """Position (0 = first) of each Gaussian in mask when sorted by tile_pos of its tile (ascending), then w descending
    (w None: file order), ties in file order; -1 outside mask. Two stable sorts, no packed key (exact at any tile size).
    need: only the whole tiles, in tile_pos order, that hold the first `need` Gaussians of mask get positions."""
    if need is not None:
        cnt = torch.segment_reduce(mask.double(), 'sum', lengths=self.lengths)
        ot = torch.argsort(tile_pos)  # tiles in send order (tile_pos distinct)
        k = int(torch.searchsorted(torch.cumsum(cnt[ot], 0), torch.tensor([float(need)], device=DEV, dtype=torch.float64))) + 1
        keep = torch.zeros(self.n_tiles, dtype=torch.bool, device=DEV)
        keep[ot[:k]] = True
        mask = mask & keep[self.tile_of]
    idx = torch.nonzero(mask).reshape(-1)  # flat order = file order inside each tile
    if w is not None:
        idx = idx[torch.sort(w[idx], descending=True, stable=True)[1]]
    idx = idx[torch.sort(tile_pos[self.tile_of[idx]], stable=True)[1]]
    pos = torch.full((self.n_total,), -1, dtype=torch.int64, device=DEV)
    pos[idx] = torch.arange(len(idx), device=DEV)
    return pos


Scene._lex_positions = _lex_positions


class _Lap:
    """Stage timer: each call stores the ms since the previous call in st[name]; no-op when st is None."""
    def __init__(self, st):
        self.st = st
        self.t = time.monotonic()

    def __call__(self, name):
        if self.st is None:
            return
        torch.cuda.synchronize()
        now = time.monotonic()
        self.st[name] = (now - self.t) * 1e3
        self.t = now


class User:
    def __init__(self, sid, n_total, n_tiles):
        self.sid = sid
        self.sent = torch.zeros(n_total, dtype=torch.bool, device=DEV)
        self.bytes_sent = 0
        self.bw = 0.0  # link rate of the last tick, bytes/s
        self.log = None
        self.wire = None  # wire bytes per Gaussian measured from the edge's coded bytes (codec spz); None = raw rows
        self.last_n = self.last_est = 0  # Gaussians and estimated bytes of the previous reply
        self.out_until = np.zeros(n_tiles)  # per tile: not sent again before this time (time.monotonic), after the viewer evicted it


def gaussian_budget(bw, tick, margin, backlog, wire, loop_s=0.0):
    """Gaussians to send this tick: what the link (bw bytes/s) carries until the next tick, times the margin, minus the
    queue: the bytes not yet confirmed by the viewer beyond the ones the report loop (loop_s) holds."""
    return int(max(0.0, bw * (tick * margin + loop_s) - backlog) // wire)


def link_bw(known_mbps, bw_est):
    """Link rate in bytes/s for this tick: the known cap (full knowledge), else the rate the edge put in the request (the relay's QUIC rate, or QUIC's initial rate before the first one). No ramp, no estimate of our own."""
    return known_mbps * 1e6 / 8 if known_mbps else bw_est


def plan(S: Scene, a, u: User, t_client, bytes_rx, c2w, fov_x, cam=None, q=None, coded_bytes=0, bw_est=0.0, full=False, evicted=(), loop_s=0.0):
    now = time.monotonic()
    if len(evicted):  # the viewer's buffer dropped these tiles: their Gaussians are not there, and none comes back inside the horizon
        ev = np.asarray(evicted, np.int64)
        gone = torch.zeros(S.n_tiles, dtype=torch.bool, device=DEV)
        gone[torch.as_tensor(ev, device=DEV)] = True
        u.sent &= ~gone[S.tile_of]
        u.out_until[ev] = now + a.buffer_horizon_s
    waiting = u.out_until > now
    blocked = u.sent | torch.as_tensor(waiting, device=DEV)[S.tile_of] if waiting.any() else u.sent
    if coded_bytes > 0 and u.last_n > 0:  # codec spz: replace last reply's byte estimate by what was sent, and size the next reply by it
        u.bytes_sent += coded_bytes - u.last_est
        u.wire = coded_bytes / u.last_n
    wire = u.wire or S.row_bytes + 4
    backlog = u.bytes_sent - bytes_rx
    u.bw = link_bw(a.known_mbps, bw_est)
    n = gaussian_budget(u.bw, a.tick, a.margin, backlog, wire, loop_s)
    cam = cam or S.camera(c2w, fov_x)
    st = {} if u.log is not None else None
    key, vis = S.keys(a.policy, a.gamma, cam, q, st, sent=blocked, need=n, in_view_only=full)
    lap = _Lap(st)
    key.masked_fill_(blocked, -math.inf)
    n = min(n, int(torch.isfinite(key).sum()))
    if n > 0:
        val, idx = torch.topk(key, n)
        idx = idx[torch.isfinite(val)]
        u.sent[idx] = True
        idx = idx.to(torch.int32).cpu().numpy()
    else:
        idx = np.zeros(0, np.int32)
    u.bytes_sent += len(idx) * wire
    u.last_n, u.last_est = len(idx), len(idx) * wire
    vis_tiles = torch.nonzero(vis).reshape(-1).to(torch.int32).cpu().numpy()
    lap('select')
    if u.log is not None:
        torch.cuda.synchronize()
        u.log.write(f'{now:.4f},{t_client:.4f},{(time.monotonic() - now) * 1e3:.2f},{len(vis_tiles)},{len(idx)},'
                    f'{u.bw * 8 / 1e6:.1f},{loop_s:.4f},{backlog},{bytes_rx},{u.bytes_sent},{int(u.sent.sum())},'
                    + ','.join(f'{st.get(k, 0.0):.2f}' for k in STAGES) + '\n')
        u.log.flush()
    return idx, vis_tiles


def serve(S: Scene, a):
    users = {}
    Path(a.socket).unlink(missing_ok=True) if sys.version_info >= (3, 8) else \
        (Path(a.socket).exists() and Path(a.socket).unlink())
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(a.socket)
    srv.listen(64)
    if a.log_dir:
        Path(a.log_dir).mkdir(parents=True, exist_ok=True)
    # warm-up ticks (CUDA kernels, LGBM)
    tr = json.loads(Path(a.trace).read_text())
    for _ in range(4):  # TorchScript fuses on the 2nd-3rd call
        plan(S, a, User(-1, S.n_total, S.n_tiles), 0.0, 0, np.array(tr['frames'][0]['transform_matrix'], np.float32),
             tr['camera_angle_x'], bw_est=1e6)
    print(f'[scheduler] {a.policy} gamma={a.gamma} tick={a.tick}s on {a.socket}: {S.n_tiles} tiles, '
          f'{S.n_total} Gaussians', flush=True)

    # Connection threads queue their request; one worker serves everything pending as a batch, so the tile model
    # is called once per batch (one call per user overruns the tick).
    pending = queue.Queue()
    blog = open(Path(a.log_dir) / f'batches_{Path(a.socket).stem}.csv', 'w') if a.log_dir else None  # one per selector process
    if blog:
        blog.write('t_server,n_requests,model_ms,total_ms\n')

    def worker():
        while True:
            batch = [pending.get()]
            while True:
                try:
                    batch.append(pending.get_nowait())
                except queue.Empty:
                    break
            t0 = time.monotonic()
            cams = [S.camera(r['c2w'], r['fov_x']) for r in batch]
            qs = [None] * len(batch)
            if a.policy in ('global', 'tile_partial'):
                q = S.q_hat(np.vstack([S.features(c) for c in cams])).reshape(len(batch), S.n_tiles)
                qs = list(q)
            t1 = time.monotonic()
            for r, cam, q in zip(batch, cams, qs):
                sid = r['sid']
                if sid not in users:
                    users[sid] = User(sid, S.n_total, S.n_tiles)
                    if a.log_dir:
                        users[sid].log = open(Path(a.log_dir) / f'ticks_{sid}.csv', 'w')
                        users[sid].log.write('t_server,t_client,compute_ms,n_visible_tiles,n_sent,bw_mbps,loop_s,'
                                             'backlog_bytes,bytes_rx,bytes_sent,n_sent_total,'
                                             + ','.join(f'{k}_ms' for k in STAGES) + '\n')
                r['out'] = plan(S, a, users[sid], r['t'], r['rx'], r['c2w'], r['fov_x'], cam, q, r['coded'], r['bw'], r['full'], r['evicted'], r['loop_s'])
                r['done'].set()
            if blog:
                blog.write(f'{t0:.4f},{len(batch)},{(t1 - t0) * 1e3:.2f},{(time.monotonic() - t0) * 1e3:.2f}\n')
                blog.flush()

    def conn_loop(c):
        # handshake: the edge sends the request layout version and the fixed part's size (a mismatch of --bw-in-request between the
        # two reads shifted poses), the selector sends tile offsets, so the edge maps flat positions to (tile, row) without reading the catalog.
        # An edge of another build may send a shorter handshake and wait for the reply: both would wait forever, so the
        # handshake has HANDSHAKE_S (the thread then dies on the timeout and its socket closes: the edge reads end-of-stream)
        req = REQ_BW if a.bw_in_request else REQ
        c.settimeout(HANDSHAKE_S)
        version, size = struct.unpack('<II', c.recv(8, socket.MSG_WAITALL))
        c.settimeout(None)
        assert version == REQUEST_VERSION, f'edge sends request layout version {version}, the selector expects {REQUEST_VERSION}: edge and selector are from different builds'
        assert size == req.size, f'edge sends {size} B requests, the selector (bw_in_request={a.bw_in_request}) expects {req.size} B: --bw-in-request on one side only'
        c.sendall(struct.pack('<I', S.n_tiles) + S.off_np.astype('<u8').tobytes())
        f = c.makefile('rb')
        while True:
            b = f.read(req.size)
            if len(b) < req.size:
                return
            sid, t, rx, *rest = req.unpack(b)
            full, n_ev = struct.unpack('<II', f.read(8))
            evicted = np.frombuffer(f.read(4 * n_ev), '<u4').astype(np.int64)
            assert (evicted < S.n_tiles).all(), f'viewer {sid} reports evicted tile ids beyond the {S.n_tiles} tiles'
            r = dict(full=bool(full), evicted=evicted, sid=sid, t=t, rx=rx, c2w=np.array(rest[:16], np.float32).reshape(4, 4), fov_x=rest[16], coded=rest[17], loop_s=rest[18],
                     bw=rest[19] if a.bw_in_request else 0.0, done=threading.Event())
            pending.put(r)
            r['done'].wait()
            idx, vis = r['out']
            c.sendall(struct.pack('<I', len(idx)) + idx.tobytes() + struct.pack('<I', len(vis)) + vis.tobytes())

    threading.Thread(target=worker, daemon=True).start()
    while True:
        c, _ = srv.accept()
        threading.Thread(target=conn_loop, args=(c,), daemon=True).start()

def selftest(S: Scene, a):
    """Weights equal VCUTS's compute_gaussian_weights_v2 on trace frame 0; time each policy's tick."""
    tr = json.loads(Path(a.trace).read_text())
    c2w = np.array(tr['frames'][0]['transform_matrix'], np.float32)
    cam = S.camera(c2w, tr['camera_angle_x'])
    w = S.screen_area(cam)
    d = io_3dgs.GaussianModelV2(json.loads((Path(a.catalog) / 'catalog.json').read_text())['source_ply']).data
    flat = np.load(Path(a.catalog) / 'catalog.npz')['flat_indices']
    ref = uc.compute_gaussian_weights_v2(
        'screen_area', **{k: d[k]['data'][flat] for k in ('opacity', 'scale_0', 'scale_1', 'scale_2')},
        xyz=torch.tensor(np.stack([d[k]['data'][flat] for k in 'xyz'], 1), device=DEV),
        **{f'rot_{i}': torch.tensor(d[f'rot_{i}']['data'][flat], device=DEV) for i in range(4)},
        world_view=cam.world_view_transform, proj=cam.projection_matrix, img_w=S.w, img_h=S.h,
        fov_x=cam.FoVx, fov_y=cam.FoVy)
    rel = ((w - ref).abs() / ref.abs().clamp(min=1e-12))[ref > 0]
    print(f'weights vs VCUTS: {float((rel < 1e-3).float().mean()) * 100:.2f} % within 0.1 %, '
          f'sum ratio {float(w.sum() / ref.sum()):.6f}')
    assert float((rel < 1e-2).float().mean()) > 0.999
    for pol in POLICIES:
        a.policy = pol
        u = User(0, S.n_total, S.n_tiles)
        for i in range(4):
            t0 = time.monotonic()
            idx, vis = plan(S, a, u, 0.0, u.bytes_sent, c2w, tr['camera_angle_x'], bw_est=100e6 / 8)
            torch.cuda.synchronize()
            ms = (time.monotonic() - t0) * 1e3
        tiles = S.tile_of[torch.tensor(idx[:2000].astype(np.int64), device=DEV)].unique().numel()
        print(f'{pol:13s} tick {ms:6.1f} ms, {len(vis)} visible tiles, sent {len(idx)} '
              f'(first 2000 span {tiles} tiles)')
        # with ample bandwidth every Gaussian is sent within a few ticks, every visible one before any out-of-view one
        u = User(0, S.n_total, S.n_tiles)
        parts = []
        while int(u.sent.sum()) < S.n_total and len(parts) < 100:  # 1.9 M per tick: Campus (56 M) needs 31
            idx, vis = plan(S, a, u, 0.0, u.bytes_sent, c2w, tr['camera_angle_x'], bw_est=10e9 / 8)
            parts.append(idx)
        idx = np.concatenate(parts)
        in_view = torch.zeros(S.n_tiles, dtype=torch.bool, device=DEV)
        in_view[torch.tensor(vis.astype(np.int64), device=DEV)] = True
        seen = in_view[S.tile_of[torch.tensor(idx.astype(np.int64), device=DEV)]]
        assert len(idx) == S.n_total, (len(idx), S.n_total)
        assert not bool((~seen[:-1] & seen[1:]).any()), 'an out-of-view Gaussian went before a visible one'


def selftest_buffer(S: Scene, a, c2w, fov_x):
    """Client buffer report: an evicted tile's Gaussians are selectable again only after the horizon; while full only
    Gaussians in view are returned."""
    a.policy, a.buffer_horizon_s = 'global', 0.3

    def tick(u, **kw):
        return plan(S, a, u, 0.0, u.bytes_sent, c2w, fov_x, bw_est=10e9 / 8, **kw)
    u = User(0, S.n_total, S.n_tiles)
    for _ in range(100):
        idx, vis = tick(u)
        if bool(u.sent.all()):
            break
    assert bool(u.sent.all())
    k = int(vis[0])
    pos_k = np.arange(S.off_np[k], S.off_np[k + 1])
    idx, _ = tick(u, evicted=[k])
    assert len(idx) == 0 and not bool(u.sent[int(pos_k[0]):int(pos_k[-1]) + 1].any()), 'evicted tile sent again inside the horizon'
    time.sleep(a.buffer_horizon_s + 0.05)
    idx, _ = tick(u)
    assert np.array_equal(np.sort(idx), pos_k), 'evicted tile not selectable again after the horizon'
    u = User(0, S.n_total, S.n_tiles)
    parts = []
    for _ in range(100):
        idx, vis = tick(u, full=True)
        if len(idx) == 0:
            break
        parts.append(idx)
    idx = np.concatenate(parts)
    in_view = np.zeros(S.n_tiles, bool)
    in_view[vis.astype(np.int64)] = True
    assert in_view[S.tile_of[torch.as_tensor(idx.astype(np.int64), device=DEV)].cpu().numpy()].all(), 'full buffer: an out-of-view Gaussian was sent'
    assert len(idx) == int(S.n_gs[in_view].sum()), (len(idx), int(S.n_gs[in_view].sum()))
    print(f'buffer report: evicted tile {k} out for {a.buffer_horizon_s} s then back; full: {len(idx)} Gaussians of {int(in_view.sum())} visible tiles only')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--catalog', type=Path, required=True)
    p.add_argument('--model-dir', type=Path, default=None,
                   help="default: the catalog's model_dir (energy version when weights.opacity_power != 1)")
    p.add_argument('--policy', choices=POLICIES, default='global')
    p.add_argument('--gamma', type=float, default=1.0, help='global only: key = (q̂/W)^gamma · w')
    p.add_argument('--weight', choices=('screen_area', 'volume', 'surface_area'), default='screen_area',
                   help='Gaussian weight: opacity^P x screen area (client pose), x volume, or x surface area')
    p.add_argument('--buffer-horizon-s', type=float, default=0.0,
                   help='a tile the viewer evicted is not sent again for this long (the client buffer horizon; 0 = no wait)')
    p.add_argument('--tick', type=float, default=0.3, help='seconds; must match the edge')
    p.add_argument('--margin', type=float, default=1.2)
    p.add_argument('--known-mbps', type=float, default=None, help='full knowledge: bandwidth = this cap, no estimate')
    p.add_argument('--bw-in-request', action='store_true', help="bandwidth = the value in each request: the client's estimate or the relay's QUIC rate (the edge needs --bw-source client|relay); "
                   'one of --known-mbps and --bw-in-request is required')
    p.add_argument('--visibility-box', choices=('cell', 'extent'), default='cell', help='box of the tile-in-view test (config visibility.box)')
    p.add_argument('--socket', default='/tmp/vcuts_scheduler.sock')
    p.add_argument('--log-dir', default=None)
    p.add_argument('--selftest', action='store_true')
    p.add_argument('--trace', default=None, help='a camera path file: warm-up and selftest poses (run_round.py passes the run\'s first); default the scene\'s eval trace')
    a = p.parse_args()
    if not (a.known_mbps or a.bw_in_request or a.selftest):
        p.error('give --known-mbps or --bw-in-request: the selector has no estimate of its own')
    scene = json.loads((a.catalog / 'catalog.json').read_text())['scene']
    cj = json.loads((a.catalog / 'catalog.json').read_text())
    # VCUTS is opacity^1 throughout (its tile quality model too); our methods are opacity^P throughout
    md = a.model_dir or (Path(cj['model_dir']) if a.policy == 'tile_partial' else default_model_dir(cj))
    if a.visibility_box == 'extent' and not a.model_dir:  # the model whose v_k input was computed on the extent boxes
        md = md.with_name(md.name + '_extent')
    a.trace = a.trace or str(Path(__file__).resolve().parents[1] / f'data/exp-dataset/{scene}/sparse_views_eval.json')
    if not Path(a.trace).exists():  # large scenes: no VCUTS eval trace; warm up on the first camera path
        a.trace = str(Path(__file__).resolve().parents[1] / f'data/traces/{scene}_users30/u0.json')
    t0 = time.time()
    S = Scene(a.catalog, md, CFG['render']['width'], CFG['render']['height'], a.visibility_box)
    S.vi = {'screen_area': None, 'volume': S.vol, 'surface_area': S.surf}[a.weight]
    assert a.policy != 'tile_partial' or not getattr(S, 'model_energy', False), f'VCUTS needs the opacity^1 tile quality model, got {md}'
    if a.weight != 'screen_area' and a.policy in ('tile_partial', 'vd_lod') and not a.selftest:
        print(f'[scheduler] warning: --weight {a.weight} ignored by {a.policy} (VCUTS: opacity x screen area; tile-based: file order)', flush=True)
    print(f'[scheduler] loaded {scene} in {time.time() - t0:.1f}s', flush=True)
    if a.selftest:
        selftest(S, a)
        tr = json.loads(Path(a.trace).read_text())
        selftest_buffer(S, a, np.array(tr['frames'][0]['transform_matrix'], np.float32), tr['camera_angle_x'])
    else:
        serve(S, a)
