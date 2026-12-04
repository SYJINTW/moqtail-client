"""Offline rate-distortion of four Gaussian orders on one scene (Exp. 1 of the final set): for each test camera, every method puts
all Gaussians of the scene in one order, the order is cut at each budget (% of the scene's Gaussians), the kept Gaussians are
rendered and compared with the full-model render at the same camera (PSNR capped at 60, SSIM, LPIPS). One CSV row per
(scene, camera, method, budget_pct). A Gaussian's rank in the order plays its arrival time, so edge/eval_scene.py's
reference, held_renders and metrics do the rendering and scoring.
  python edge/offline_rd.py <scene> [--q measured] [--cams 1,2 | --shard i/n | --limit n] [--budget-tiles 1,2,4,8] --out <dir>     (gaussian_splatting env, one GPU)
--cameras FILE --q-file NPZ: other cameras with their own q̂ (e.g. frames of the streaming runs' camera paths: what a buffer
of a given size could show at best).
Methods: ours_surface  every Gaussian by q̂_k x e_i / E_k, e = opacity² x surface area (E_k = sum of e over tile k);
         ours_projected  the same with e = opacity² x projected area at the camera;
         vcuts  tiles by q̂_k (equal-count tiles), each to its end, inside by opacity x projected area (VCUTS);
         moqsplat  the five 20 % opacity layers of data/<scene>_moqsplat (highest first, groups in order, file order inside).
Tiles with q̂ = 0 come last (file order). --q measured: q = oracle_dq.npz `mse` (the check against archived iterative_r.npz).
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_quality import LARGE_SCENE  # noqa: E402
from eval_scene import BATCH, CFG, held_renders, metrics, reference  # noqa: E402
from lean_render import lean_camera, load_scene_lean, reuse_render_buffers  # noqa: E402
from scheduler import _screen_area, gaussian_cov_surface  # noqa: E402

G = Path(__file__).resolve().parents[1]
PREP = G / 'data' / 'large_scene_prep'
SCENES = ['bicycle', 'garden', 'stump', 'building', 'residence', 'small_city', 'rubble', 'campus']
METHODS = ['ours_surface', 'ours_projected', 'vcuts', 'moqsplat']
BUDGETS = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 75, 100]  # % of the scene's Gaussians
QHAT = 'lotb_equal_count/q_hat_streamed_model.npz'  # made by the experiment's scripts/make_qhat.py from the model ours streams with
CHUNK = 8_000_000  # Gaussians per projection step (bounds the temporaries on Campus)


def scene_ply(scene):
    """The PLY whose rows the tiling, q̂ and MoQSplat files index (GS-MOQT_archive/2026-11-11_energy_variants/scripts/run.sh ply())."""
    if scene == 'small_city':
        return PREP / scene / 'leaves_no_sky.ply'
    if scene == 'campus':
        return G / 'data' / 'campus_equal_count' / 'reference.ply'
    p = json.loads((PREP / scene / 'info.json').read_text())['source']
    return Path(p) if p.startswith('/') else G / p


def projected_area(g, cam, sig):
    """sig x projected (screen) area of every Gaussian at cam (edge/scheduler.py's weight, as VCUTS computes it), in chunks."""
    wv = cam.world_view_transform
    fx, fy = 0.5 * cam.image_width / np.tan(0.5 * cam.FoVx), 0.5 * cam.image_height / np.tan(0.5 * cam.FoVy)
    lx, ly = 1.3 * np.tan(0.5 * cam.FoVx), 1.3 * np.tan(0.5 * cam.FoVy)
    out = torch.empty_like(sig)
    for s in range(0, len(sig), CHUNK):
        sl = slice(s, s + CHUNK)
        c, _, _ = gaussian_cov_surface([g._scaling[sl, i] for i in range(3)], [g._rotation[sl, i] for i in range(4)])
        out[sl] = _screen_area(g._xyz[sl], wv[:3, :3].contiguous(), wv[3, :3].contiguous(), sig[sl], c[0, 0], c[0, 1], c[0, 2], c[1, 1],
                               c[1, 2], c[2, 2], float(fx), float(fy), float(lx), float(ly), float(cam.image_width * cam.image_height))
    return out


def surface_energy(g, sig):
    """opacity² x ellipsoid surface area (the energy of the streamed single-order datasets, edge/scheduler.py Scene.surf)."""
    out = torch.empty_like(sig)
    for s in range(0, len(sig), CHUNK):
        sl = slice(s, s + CHUNK)
        out[sl] = sig[sl] ** 2 * gaussian_cov_surface([g._scaling[sl, i] for i in range(3)], [g._rotation[sl, i] for i in range(4)])[2]
    return out


def ranks(order):
    """rank[i] = position of Gaussian i in order."""
    r = torch.empty(len(order), dtype=torch.int32, device=order.device)
    r[order] = torch.arange(len(order), dtype=torch.int32, device=order.device)
    return r


def share_order(q, tile_of, e):
    """Gaussians by q̂_k x e_i / E_k, descending (zero keys last, file order); q has one entry per tile and a trailing 0."""
    E = torch.zeros(len(q), dtype=torch.float64, device=e.device).index_add_(0, tile_of, e.double())
    key = q[tile_of] * e.double() / E[tile_of].clamp(min=1e-300)
    return torch.sort(key, descending=True, stable=True).indices


def vcuts_order(q, tile_of, w):
    """Tiles by q̂_k (ties: tile index), each tile whole, inside by w descending."""
    by_w = torch.sort(w, descending=True, stable=True).indices
    tile_rank = ranks(torch.sort(q, descending=True, stable=True).indices)
    return by_w[torch.sort(tile_rank[tile_of[by_w]], stable=True).indices]


def moqsplat_ranks(scene, sig):
    """MoQSplat's order from its dataset data/<scene>_moqsplat: tracks are (group, layer), layer 0 = highest opacity; layers
    in turn, groups in order inside, file order inside a track; a Gaussian in two groups counts at its first place. Without a
    dataset: opacity quintiles, file order inside."""
    n = len(sig)
    cat = G / 'data' / f'{scene}_moqsplat' / 'catalog.npz'
    if cat.exists():
        c = np.load(cat)
        off, flat = c['index_offsets'], c['flat_indices']
        tracks = sorted(range(len(off) - 1), key=lambda t: (t % 5, t // 5))
        seq = np.concatenate([flat[off[t]:off[t + 1]] for t in tracks])
        first = np.full(n, len(seq), dtype=np.int64)
        first[seq[::-1]] = np.arange(len(seq))[::-1]
        pos = torch.from_numpy(first).to(sig.device)
        for t in range(0, len(off) - 5, 5):  # layers are opacity slices, highest first: a misaligned row mapping fails here
            lo = [sig[torch.from_numpy(flat[off[t + k]:off[t + k + 1]]).to(sig.device)].min() for k in range(5)]
            hi = [sig[torch.from_numpy(flat[off[t + k]:off[t + k + 1]]).to(sig.device)].max() for k in range(5)]
            assert all(lo[k] >= hi[k + 1] - 1e-6 for k in range(4)), f'{scene}: MoQSplat layers are not opacity slices (rows misaligned)'
        return ranks(torch.sort(pos, stable=True).indices)
    layer = ranks(torch.sort(sig, descending=True).indices).long() * 5 // n
    return ranks(torch.sort(layer, stable=True).indices)


def load_q(scene, kind, q_file):
    """(camera frame indices, per-tile q (cameras x tiles)): the q̂ of the test cameras, or the measured oracle MSE."""
    if kind == 'measured':
        z = np.load(PREP / scene / 'lotb_equal_count' / 'oracle_dq.npz')
        return z['camera_indices'].astype(int), z['mse'].astype(np.float64)
    z = np.load(q_file or PREP / scene / QHAT)
    t = z['part'] == 'test'
    return z['camera_indices'][t].astype(int), z['q_hat'][t].astype(np.float64)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('scene', choices=SCENES)
    p.add_argument('--q', default='q_hat', choices=['q_hat', 'measured'])
    p.add_argument('--q-file', type=Path, help='q̂ npz (default: QHAT, the q̂ of the model ours streams with)')
    p.add_argument('--cameras', type=Path, help='camera file whose frames the q̂ file indexes (default: the scene\'s cameras_200.json), e.g. frames of camera paths')
    p.add_argument('--cams', help='comma-separated frame indices (default: every test camera)')
    p.add_argument('--shard', default='0/1', help='i/n: every n-th camera from the i-th (cameras split over GPUs)')
    p.add_argument('--limit', type=int, help='only the first n cameras')
    p.add_argument('--methods', default=','.join(METHODS))
    p.add_argument('--budgets', default=','.join(str(b) for b in BUDGETS))
    p.add_argument('--budget-tiles', help='budgets as numbers of tiles instead (e.g. 1,2,4,8): k x the mean tile size, the CSV\'s budget_pct its share of the scene')
    p.add_argument('--out', type=Path, required=True, help='<out>/<scene>[_shardI].csv')
    a = p.parse_args()
    W, H = CFG['render']['width'], CFG['render']['height']
    methods, budgets = a.methods.split(','), [float(b) for b in a.budgets.split(',')]
    cams, Q = load_q(a.scene, a.q, a.q_file)
    sel = np.arange(len(cams))
    if a.cams:
        sel = np.nonzero(np.isin(cams, [int(c) for c in a.cams.split(',')]))[0]
    i, n_sh = (int(x) for x in a.shard.split('/'))
    sel = sel[i::n_sh][:a.limit]
    a.out.mkdir(parents=True, exist_ok=True)
    f_out = a.out / (f'{a.scene}.csv' if n_sh == 1 else f'{a.scene}_shard{i}.csv')
    done = set()
    if f_out.exists():
        done = {int(r['camera']) for r in csv.DictReader(open(f_out))}
    fh = open(f_out, 'a', newline='')
    w_csv = csv.writer(fh)
    if not done:
        w_csv.writerow(['scene', 'camera', 'method', 'budget_pct', 'psnr', 'ssim', 'lpips'])
    tr = json.loads((a.cameras or PREP / a.scene / 'cameras_200.json').read_text())
    tiling = np.load(PREP / a.scene / 'tilings' / 'equal_count.npz')
    off, flat = tiling['index_offsets'].astype(np.int64), tiling['flat_indices'].astype(np.int64)
    n, n_tiles = len(flat), len(off) - 1
    large = n > LARGE_SCENE
    batch = 4 if large else BATCH
    reuse_render_buffers()
    bg = torch.zeros(3, H, W, device='cuda')
    metrics(bg, [bg] * batch, batch)  # cuDNN takes its memory before the scene fills the GPU (eval_scene.py)
    t0 = time.time()
    g = load_scene_lean(str(scene_ply(a.scene)), feats_device='cpu' if large else 'cuda', cached=large)
    sig = torch.sigmoid(g._opacity[:, 0])
    tile_of = torch.full((n,), n_tiles, dtype=torch.int64, device='cuda')  # rows in no tile: after every tile
    tile_of[torch.from_numpy(flat).cuda()] = torch.repeat_interleave(torch.arange(n_tiles, device='cuda'), torch.from_numpy(np.diff(off)).cuda())
    e_surface = surface_energy(g, sig)
    rank_moq = moqsplat_ranks(a.scene, sig) if 'moqsplat' in methods else None
    # per-scene arrays wait in RAM while the renders run: Campus's widest views leave 4 GB of the 24 GB beside the render buffers
    static = [x.cpu() if x is not None else None for x in (sig, tile_of, e_surface, rank_moq)]
    del sig, tile_of, e_surface, rank_moq
    if a.budget_tiles:  # a tile is 0.18 % (Campus) to 2 % (Stump) of a scene: % budgets compare different numbers of tiles
        budgets = [100 * float(k) / n_tiles for k in a.budget_tiles.split(',')]
    counts = [min(n, round(b / 100 * n)) for b in budgets]
    print(f'{a.scene}: {n} Gaussians, {n_tiles} tiles, {len(sel)} cameras, setup {time.time() - t0:.0f} s', flush=True)
    secs = []
    for ci in sel:
        cam_idx = int(cams[ci])
        if cam_idx in done:
            continue
        t1 = time.time()
        cam = lean_camera(dict(tr['frames'][cam_idx], camera_angle_x=tr['camera_angle_x']), W, H)
        q = torch.cat([torch.from_numpy(Q[ci]).cuda(), torch.zeros(1, dtype=torch.float64, device='cuda')])
        mask, vis, gt = reference(g, cam, bg)
        sig, tile_of, e_surface, rank_moq = [x.cuda() if x is not None else None for x in static]
        area = projected_area(g, cam, sig)  # opacity x projected area (the VCUTS weight)
        rk = {}  # per method: the visible Gaussians' ranks only (the full-size rank arrays would sit beside the render buffers on Campus)
        for m in methods:
            if m == 'ours_surface':
                rk[m] = ranks(share_order(q, tile_of, e_surface))[vis]
            elif m == 'ours_projected':
                rk[m] = ranks(share_order(q, tile_of, area * sig))[vis]
            elif m == 'vcuts':
                rk[m] = ranks(vcuts_order(q, tile_of, area))[vis]
            else:
                rk[m] = rank_moq[vis]
        del area, q, sig, tile_of, e_surface, rank_moq
        torch.cuda.empty_cache()
        res = []
        for m in methods:
            rv = rk[m]
            held = [(len(k), k) for k in (torch.nonzero(rv < c, as_tuple=True)[0].int() for c in counts)]
            imgs = held_renders(g, mask, cam, bg, held)[0]
            res.append(metrics(gt, imgs, batch))
            del imgs
        for m, (ps, ss, lp) in zip(methods, res):
            for b, x, y, z in zip(budgets, ps, ss, lp):
                w_csv.writerow([a.scene, cam_idx, m, b, min(x, 60.0), y, z])
        fh.flush()
        del mask, vis, gt, rk
        torch.cuda.empty_cache()
        secs.append(time.time() - t1)
        print(f'camera {cam_idx}: {secs[-1]:.1f} s', flush=True)
    print(f'{a.scene} done: {len(secs)} cameras, mean {np.mean(secs) if secs else 0:.1f} s per camera, peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB', flush=True)


if __name__ == '__main__':
    main()
