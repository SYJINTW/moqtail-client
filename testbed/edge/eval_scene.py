"""Score many runs of one scene in one pass: the one scorer (driven by edge/score_runs.py): the scene and its
decoded copy are loaded once, and at each pose of a camera path the visible set and the full-model reference are
computed once and shared by every run on that path (12 methods x 2 caps per path in Exp. 1).

  python edge/score_runs.py <folder> ... --gpus 0 1 --logs <dir>      (the one command; it calls this per group of runs)
  python edge/eval_scene.py <run_dir> [<run_dir> ...] [--vmaf-frames] [--demo-frames --users U --every 1 --out D]      (gaussian_splatting env, one GPU)
Every run must be of the same scene and decoded scene. Runs that already have quality.csv are skipped.
quality.csv also has `uncovered` (share of the pixels the whole (decoded) scene covers that the run leaves empty, covered = accumulated
opacity >= COVERED = 0.5) and `render_ms` (GPU time of rendering only the Gaussians held at that time and visible at that pose; 0 when nothing was held).
Each quality.csv gets a scorer.json beside it: git hash of edge/, COVERED, --every.
Client buffer runs (`--buffer-mb`: viewer_<u>/evictions.csv, arrivals.csv `kept`; server-ranked: also dropped.bin, edge/arrival_log.py) and whole-tile runs (client.json `delivery`) are scored on what the client held at each time (held_intervals).
--vmaf-frames: also writes viewer_<u>_{dist,ref}.mkv per run (the reference video is written once per path and hardlinked
into each run) and vmaf_frames/FRAMES_DONE when the run's last viewer is written; edge/score_runs.py scores them (edge/vmaf_run.py). A run that
has quality.csv but no FRAMES_DONE is rendered again for the frames only (its quality.csv stays; --every must be its own).
"""
import argparse
import csv
import json
import os
import resource
import time
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import contextlib, collections
PROF = collections.defaultdict(float)
PROFILING = False  # --profile: seconds per step (GPU synchronised around each) in a profile_s line


@contextlib.contextmanager
def tm(name):
    if not PROFILING:
        yield
        return
    torch.cuda.synchronize()
    t = time.time()
    yield
    torch.cuda.synchronize()
    PROF[name] += time.time() - t


class RefStats:
    """What gs_ssim and LPIPS take from the reference image of one pose: its Gaussian-window means and variances (on one
    copy, broadcast against a batch: the same values as on a batch of copies) and its normalised AlexNet features (set by
    lpips() from the batch slot that holds the reference: a member's features do not depend on its batch mates, but do
    on the batch size). Same operations on the same shapes as gs_ssim / LPIPS.forward, so the same values."""
    def __init__(self, gt):
        import torch.nn.functional as F
        from lpips import normalize_tensor
        self.gt = gt.unsqueeze(0)
        self.F, self.norm = F, normalize_tensor
        self.window = create_window(11, 3).cuda().type_as(gt)
        self.mu2 = F.conv2d(self.gt, self.window, padding=5, groups=3)
        self.sigma2_sq = F.conv2d(self.gt * self.gt, self.window, padding=5, groups=3) - self.mu2.pow(2)
        self.feats = None

    def ssim(self, im):
        conv = lambda x: self.F.conv2d(x, self.window, padding=5, groups=3)  # noqa: E731
        mu1 = conv(im)
        mu1_sq, mu2_sq, mu1_mu2 = mu1.pow(2), self.mu2.pow(2), mu1 * self.mu2
        sigma1_sq = conv(im * im) - mu1_sq
        sigma12 = conv(im * self.gt) - mu1_mu2
        C1, C2 = 0.01 ** 2, 0.03 ** 2
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + self.sigma2_sq + C2))
        return ssim_map.mean(1).mean(1).mean(1)

    def lpips(self, im, gt_slot=None, distances=True):
        """gt_slot: the batch member that is the reference (first call of a pose)."""
        m = _get_lpips_fn()
        outs = [self.norm(o) for o in m.net(m.scaling_layer(im * 2 - 1))]
        if gt_slot is not None:
            self.feats = [o[gt_slot:gt_slot + 1] for o in outs]
        if not distances:
            return torch.zeros(0)
        val = 0
        for k, o in enumerate(outs):
            d = (o - self.feats[k]) ** 2
            val += lpips_spatial_average(m.lins[k](d), keepdim=True)
        return val


BATCH = 8  # images per metrics batch
CODES_DEVICE = 'cpu'
COVERED = 0.5  # accumulated opacity from which a pixel counts as covered (1/255 saturates: faint large Gaussians cover the whole view)


def reference(g, cam, bg):
    """Visible Gaussians of the pose (mask, and their indices in ViewSubset order) and the full-model reference image."""
    W, H = CFG['render']['width'], CFG['render']['height']
    with tm('ref_touches_view'):
        mask = touches_view(g, cam, W, H)
        vis = torch.nonzero(mask, as_tuple=True)[0]
    with tm('ref_viewsubset'):
        rv = ViewSubset(g, mask, cam, pos=False)
    with tm('ref_render'):
        gt = render_img(rv, cam, bg, torch.ones(rv.n, device='cuda'))
    return mask, vis, gt


def held_cap(run: dict, ud: Path, row_bytes: int, n_scene: int) -> int:
    """Most Gaussians the viewer can hold at once: all it received, at most its buffer limit plus 10 % (arrivals between
    two buffer checks can pass the limit by one loop's worth)."""
    f = ud / 'arrivals.csv'
    if not f.exists():
        return n_scene
    with open(f) as fh:
        rd = csv.DictReader(fh)
        col = 'rows' if 'rows' in rd.fieldnames else 'count'
        got = sum(int(r[col] or 0) for r in rd)  # rows without Gaussians leave it empty
    if run.get('buffer_enabled'):
        got = min(got, int(1.1 * run['buffer_mb'] * 1e6 / row_bytes))
    return min(got, n_scene)


def held_renders(gd, mask, cam, bg, held_at):
    """Per run, the render of what it held among the pose's visible Gaussians (held_at: (Gaussians held, their local
    positions in the decoded view)), the share of the pixels the whole decoded scene covers that it leaves empty, and
    its GPU render time (None when nothing was held)."""
    with tm('pose_viewsubset'):
        rv = ViewSubset(gd, mask, cam, pos=False, lazy_colors=True)  # same Gaussians as the full-model view, decoded values
    with tm('pose_full_render'):
        # the decoded scene whole: a run holding all of it scores 0, the codec's own losses (opacity rounded to 0) are not holes
        full_cov = render_img_opacity(rv, cam, bg, torch.ones(rv.n, device='cuda'))[1] >= COVERED
    with tm('pose_colors'):  # colours only of what some run held (a quarter of the view's Gaussians on Campus)
        some = torch.zeros(rv.n, dtype=torch.bool, device='cuda')  # a mask, not a concatenation: 12 unlimited-buffer runs of Campus ran out of GPU memory
        for _, kp in held_at:
            some[kp.long()] = True
        rv.fill_colors(torch.nonzero(some, as_tuple=True)[0])
    imgs, unc, tim = [], [], []
    for n, keep in held_at:
        if n == 0:
            img, cov = torch.zeros_like(bg), torch.zeros_like(full_cov)
            tim.append(None)
        else:
            with tm('run_only'):
                held_rv = rv.only(keep.long())  # only what the client held: the render time grows with it
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            with tm('run_render'):
                img, op = render_img_opacity(held_rv, cam, bg, torch.ones(held_rv.n, device='cuda'))
            e1.record()
            del held_rv  # before the next run's copy: one held copy at a time (a whole-scene client: 56 B per visible Gaussian)
            tim.append((e0, e1))
            cov = op >= COVERED
        # share of the pixels the whole decoded scene covers that this render leaves empty (0 when the full model covers none)
        unc.append((full_cov & ~cov).sum() / full_cov.sum().clamp(min=1))
        imgs.append(img)
    unc = torch.stack(unc).tolist()
    return imgs, unc, [0.0 if x is None else x[0].elapsed_time(x[1]) for x in tim]  # events done: .tolist() synchronised


def metrics(gt, imgs, batch):
    """PSNR, SSIM, LPIPS of each image against gt, in batches of exactly `batch` images: LPIPS and SSIM change with the
    batch size (not with the batch mates), so a fixed size keeps a run's scores independent of the other runs of its pass.
    The reference fills the slot after the last image and the padding: the batch holding it is scored first and gives
    the reference's LPIPS features (one AlexNet pass for them only when the images fill every batch)."""
    with tm('m_refstats'):
        ref_stats = RefStats(gt)
    n = len(imgs)
    slots = imgs + [gt] * (1 + -(n + 1) % batch)
    first = n // batch
    ps, ss, lp = {}, {}, {}
    for b in [first] + [b for b in range(len(slots) // batch) if b != first]:
        im = torch.stack(slots[b * batch:(b + 1) * batch])
        js = range(b * batch, min((b + 1) * batch, n))
        with torch.no_grad():
            if js:  # else a batch of the reference alone, for its features
                with tm('m_psnr'):
                    ps.update(zip(js, gs_psnr(im, ref_stats.gt).view(-1).tolist()))
                with tm('m_ssim'):
                    ss.update(zip(js, ref_stats.ssim(im).view(-1).tolist()))
            with tm('m_lpips'):
                lp.update(zip(js, ref_stats.lpips(im, n % batch if b == first else None, bool(js)).view(-1).tolist()))
    return [ps[j] for j in range(n)], [ss[j] for j in range(n)], [lp[j] for j in range(n)]

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_quality import LARGE_SCENE, CFG, ViewSubset, frame_writer, load_scene_lean, ply_header, \
    read_arrivals, render_img, to_rgb8, touches_view, whole_tile, write_scorer_json, edge_git  # noqa: E402
from lean_render import GEOMETRY_BYTES, drawn_mask, geometry_to_gpu, lean_camera, mapped, render_img_opacity, reuse_render_buffers, unmap  # noqa: E402
from selection_core import gs_psnr, _get_lpips_fn  # noqa: E402
from methods import client_ranked  # noqa: E402
from utils.loss_utils import create_window  # noqa: E402
from lpips.lpips import spatial_average as lpips_spatial_average  # noqa: E402


def server_held_intervals(ud: Path, cj: dict, flat: np.ndarray):
    """Server-ranked run with a client buffer: every row the client kept (arrival_log.kept_rows) is held from its arrival until
    its tile's next eviction (evictions.csv, tile = track)."""
    import pandas as pd
    from arrival_log import kept_rows, next_eviction
    t, pos = kept_rows(ud)
    tile = np.searchsorted(np.asarray(cj['index_offsets']), pos, side='right') - 1
    ev = pd.read_csv(ud / 'evictions.csv')
    t1 = next_eviction(t, tile, ev.t_s.to_numpy(), ev.track.to_numpy().astype(np.int64))
    return flat[pos], t, t1


def held_intervals(run: dict, ud: Path, cj: dict, flat: np.ndarray):
    """(Gaussian index, from, until) per held stretch, replaying the client's log in time order: an object counts from
    its arrival if the client kept it (arrivals.csv `kept`), until its track is evicted (evictions.csv; `from_object`: only
    the track's objects from that one on, 0 or no such column = the whole track); whole-tile runs count a tile's objects only
    from the time its last object is held. Rows of object o of track k: off[k] + o * gaussians_per_object onwards."""
    import pandas as pd
    if not client_ranked(run.get('method')):
        return server_held_intervals(ud, cj, flat)
    tr = pd.read_csv(ud / 'tracks.csv')
    ar = pd.read_csv(ud / 'arrivals.csv')
    ar['track'] = ar.track_alias.map(dict(zip(tr.track_alias, tr.track)))
    ar = ar.dropna(subset=['track'])
    if 'kept' in ar:
        ar = ar[ar.kept == 1]
    off, gpo = cj['index_offsets'], cj['gaussians_per_object']
    assert gpo > 0, 'held_intervals: catalog without gaussians_per_object'
    ev = pd.read_csv(ud / 'evictions.csv') if (ud / 'evictions.csv').exists() else pd.DataFrame(columns=['t_s', 'track'])
    # arrivals before evictions at the same time (the client logs both under one lock, arrival first)
    events = sorted([(t, 0, int(k), int(o)) for t, k, o in zip(ar.t_s, ar.track, ar.object)] +
                    [(t, 1, int(k), int(f)) for t, k, f in zip(ev.t_s, ev.track, ev.from_object if 'from_object' in ev else [0] * len(ev))])
    whole = whole_tile(run, ud)
    n_obj = [-(-(off[k + 1] - off[k]) // gpo) for k in range(len(off) - 1)]
    held, done = {}, {}  # track -> {object: arrival}, track -> time complete
    rows_t0, rows_t1, rows_k, rows_o = [], [], [], []

    def close(k, t1, first=0):
        h = held.setdefault(k, {})
        for o in [o for o in h if o >= first]:
            t0 = done.get(k) if whole else h[o]
            if t0 is not None and t0 < t1:
                rows_k.append(k), rows_o.append(o), rows_t0.append(t0), rows_t1.append(t1)
            del h[o]
        done.pop(k, None)
    for t, kind, k, o in events:
        if kind == 0:
            h = held.setdefault(k, {})
            if o not in h:
                h[o] = t
                if len(h) == n_obj[k]:
                    done[k] = t
        else:
            close(k, t, o)
    for k in list(held):
        close(k, np.inf)
    # the rows of each held object as one index vector: object (k, o) covers off[k] + o * gpo up to its track's end
    starts = np.array([off[k] + o * gpo for k, o in zip(rows_k, rows_o)], np.int64)
    lens = np.array([min(st + gpo, off[k + 1]) - st for st, k in zip(starts, rows_k)], np.int64)
    r = np.arange(lens.sum()) + np.repeat(starts - (np.cumsum(lens) - lens), lens)
    return flat[r], np.repeat(np.array(rows_t0, np.float64), lens), np.repeat(np.array(rows_t1, np.float64), lens)


def arrival_times(run: dict, ud: Path, cj: dict, flat: np.ndarray, n_scene: int, need_times=True):
    """(per-Gaussian arrival time in s, inf if never; function t -> bytes received by t). Same received sets as
    eval_quality.received(): a Gaussian counts from the first time any of its rows is complete.
    need_times=False: None instead of the arrival times (runs scored on held_intervals use only the bytes)."""
    import pandas as pd

    def nbytes(t):
        j = np.searchsorted(bt, t, side='right')
        return int(bc[j - 1]) if j > 0 else 0
    if client_ranked(run.get('method')):
        tr = pd.read_csv(ud / 'tracks.csv')
        ar = pd.read_csv(ud / 'arrivals.csv')
        ar['track'] = ar.track_alias.map(dict(zip(tr.track_alias, tr.track)))
        ar = ar.dropna(subset=['track']).sort_values('t_s', kind='stable')
        off, hdr, rb = cj['index_offsets'], cj['header_bytes'], cj['row_bytes']
        bt, bc = ar.t_s.to_numpy(), ar.bytes.cumsum().to_numpy()
        if not need_times:
            return None, nbytes
        if 'rows' in ar and ar.rows.isna().any():  # as eval_quality.moqsplat_received
            gpo = cj.get('gaussians_per_object', 0)

            def count(r):
                k, o = int(r.track), int(r.object)
                if cj.get('coded_bytes'):
                    return min(gpo, off[k + 1] - off[k] - o * gpo)
                return (r.bytes - (hdr[k] if o == 0 else 0)) // rb
            miss = ar.rows.isna()
            ar.loc[miss, 'rows'] = ar[miss].apply(count, axis=1)
        has_rows = 'rows' in ar and ar.rows.notna().all()
        ar['cum'] = ar.groupby('track').rows.cumsum() if has_rows else ar.groupby('track').bytes.cumsum()
        row_t = np.full(off[-1], np.inf)
        prev = {}
        for k, c, t in zip(ar.track.astype(int), ar.cum.astype(np.int64), ar.t_s):
            n = int(c) if has_rows else max(0, int(c) - hdr[k]) // rb
            n = min(n, off[k + 1] - off[k])
            a = prev.get(k, 0)
            if n > a:
                row_t[off[k] + a:off[k] + n] = t
                prev[k] = n
        got = np.nonzero(np.isfinite(row_t))[0]
        o = np.argsort(row_t[got], kind='stable')
        gi, first = np.unique(flat[got[o]], return_index=True)  # earliest row of each Gaussian
        g_t = np.full(n_scene, np.inf)
        g_t[gi] = row_t[got[o]][first]
    else:
        times, cum, pos = read_arrivals(ud / 'arrivals.bin')
        g_t = None
        if need_times:
            g_t = np.full(n_scene, np.inf)
            bt_of = np.repeat(times, np.diff(np.concatenate([[0], cum])))
            g_t[flat[pos[:len(bt_of)]][::-1]] = bt_of[::-1]  # earliest batch of a Gaussian wins
        if run.get('decoded_ply'):
            a = pd.read_csv(ud / 'arrivals.csv').sort_values('t_s')
            bt, bc = a.t_s.to_numpy(), a.bytes.cumsum().to_numpy()
        else:
            bt, bc = times, cum * (cj['row_bytes'] + 4)
    return g_t, nbytes


def main():
    p = argparse.ArgumentParser()
    p.add_argument('runs', type=Path, nargs='+')
    p.add_argument('--every', type=int, default=8)
    p.add_argument('--fps', type=int, default=15)
    p.add_argument('--vmaf-frames', action='store_true')
    p.add_argument('--demo-frames', action='store_true', help='as --vmaf-frames, but H.264 into demo_frames/ (edge/make_session_video.py)')
    p.add_argument('--profile', action='store_true')
    p.add_argument('--out', type=Path, help='checks: outputs under <out>/<run path below the runs\' common folder>, the runs untouched')
    p.add_argument('--users', type=int, nargs='+', help='only these viewers (demo videos, with --every 1 --vmaf-frames --out)')
    p.add_argument('--leave-gb', type=float, default=0, help='GPU memory left free for other jobs on a shared GPU (large scenes '
                   'otherwise fill every free byte with colour rows)')
    p.add_argument('--hold-all', action='store_true', help='every run holds the whole decoded scene from the first pose: the '
                   'codec\'s own quality per pose, and the largest GPU memory a pose can need (with --out)')
    a = p.parse_args()
    assert a.out or not (a.hold_all or a.users), '--hold-all and --users score no real run: give --out'
    frames, fdir = a.vmaf_frames or a.demo_frames, 'vmaf_frames' if a.vmaf_frames else 'demo_frames'
    global PROFILING
    PROFILING = a.profile
    torch.set_num_threads(CFG['evaluation']['cpu_threads'])
    reuse_render_buffers()
    root = Path(os.path.commonpath([str(r.resolve()) for r in a.runs]))
    D = lambda r: r if a.out is None else a.out / r.resolve().relative_to(root)  # noqa: E731  (where a run's outputs go)
    W, H = CFG['render']['width'], CFG['render']['height']
    have_q = {r: (D(r) / 'quality.csv').exists() for r in a.runs}
    runs = [r for r in a.runs if not have_q[r] or (a.vmaf_frames and not (D(r) / 'vmaf_frames' / 'FRAMES_DONE').exists())]
    for r in runs:
        if have_q[r]:
            assert json.loads((D(r) / 'scorer.json').read_text())['every'] == a.every, f'{r}: quality.csv has another --every than the frames'
    if not runs:
        return
    info, cats, flats = {}, {}, {}
    for r in runs:
        run = json.loads((r / 'run.json').read_text())
        cp = Path(run['catalog']).parent
        if cp not in cats:
            cats[cp] = json.loads((cp / 'catalog.json').read_text())
            flats[cp] = np.load(cp / 'catalog.npz')['flat_indices']
        cj = cats[cp]
        dp = cj.get('decoded_ply') or run.get('decoded_ply')
        info[r] = (run, cj, flats[cp], cj['source_ply'], dp)
    # MoQSplat datasets of the small scenes name a byte-identical copy of the source PLY (preflight.py checks it)
    src = {v[3] for v in info.values()}
    dps = {v[4] for v in info.values()}
    assert len({Path(s).stat().st_size for s in src}) == 1 and len(dps) == 1, f'runs of different scenes or decoded scenes: {src} {dps}'
    src, dp = sorted(src)[0], dps.pop()
    n_scene = ply_header(Path(src))[1]
    large = n_scene > LARGE_SCENE  # Campus: memory-saving paths below
    if dp:
        assert ply_header(Path(dp))[1] == n_scene, f'decoded scene {dp} has another row count than {src}'

    # one job per (run, viewer), grouped by camera path
    def viewers(r):
        return [ud for ud in sorted(r.glob('viewer_*'), key=lambda d: int(d.name.split('_')[1]))
                if a.users is None or int(ud.name.split('_')[1]) in a.users]
    by_path = {}
    for r in runs:
        for ud in viewers(r):
            tp = (ud / 'trace_path').read_text().strip()
            by_path.setdefault(tp, []).append((r, ud))
    done = {r: 0 for r in runs}
    need = {r: len(viewers(r)) for r in runs}
    outs = {}
    for r in runs:
        D(r).mkdir(parents=True, exist_ok=True)
        f = open(D(r) / 'quality.csv.partial', 'w', newline='')
        w = csv.writer(f)
        w.writerow(['user', 'frame', 't_s', 'n_gaussians', 'mb_received', 'psnr', 'ssim', 'lpips', 'uncovered', 'render_ms', 'n_visible', 'n_visible_held'])
        outs[r] = (f, w)
    # every process this scorer starts (ffmpeg writers, git) is started now, before the scenes are loaded: Python 3.7 starts a
    # process by forking this one, and forked with the scenes loaded (20 GB, pinned) it took about 5 s a process, 11 per path
    # (Campus 2026-11-26: 175 of 643 s, and 107 s for git at the end)
    edge_git()
    writers = {}
    for tp, jobs in by_path.items():
        if frames:  # the reference video of each path written once and hardlinked into each run
            users = [int(ud.name.split('_')[1]) for _, ud in jobs]
            for r, _ in jobs:
                (D(r) / fdir).mkdir(exist_ok=True)
            ref_path = D(jobs[0][0]) / fdir / f'viewer_{users[0]}_ref.mkv'
            writers[tp] = (ref_path, frame_writer(Path(str(ref_path) + '.partial'), W, H, a.vmaf_frames),
                           [frame_writer(D(r) / fdir / f'viewer_{u}_dist.mkv.partial', W, H, a.vmaf_frames) for (r, _), u in zip(jobs, users)])
    bg = torch.zeros(3, H, W, device='cuda')
    t_start = time.time()
    cams = {tp: [] for tp in by_path}
    for tp in by_path:
        tr = json.loads(Path(tp).read_text())
        for fi in range(0, len(tr['frames']), a.every):
            cams[tp].append((fi, lean_camera(dict(tr['frames'][fi], camera_angle_x=tr['camera_angle_x']), W, H)))
    # both scenes stay loaded; at each pose the full-model reference is rendered from the original and used right away by every
    # run on that path (nothing kept between poses): memory does not grow with the number of paths or poses
    PROF['setup_cameras'] = time.time() - t_start
    batch = 4 if large else BATCH  # Campus: smaller LPIPS batches fit next to the scene
    # cuDNN takes its own GPU memory at its first use: before the scenes fill the GPU (taken next to them it failed,
    # CUDNN_STATUS_INTERNAL_ERROR)
    metrics(bg, [bg] * batch, batch)
    t0 = time.time()
    with tm('load_decoded'):  # large scenes: all of the decoded scene in pinned RAM (colours as 1 B codes), read by the GPU per view
        gd = load_scene_lean(dp, feats_device='cpu' if large else 'cuda', codes_device=CODES_DEVICE,
                             geom_device='cpu' if large else 'cuda') if dp else None
    with tm('load_original'):  # large scenes: colours in pinned RAM, then all of them or a cache of them on the GPU (below)
        g = load_scene_lean(src, feats_device='cpu' if large else 'cuda', cached=large)
    gd = gd or g
    rows = n_scene
    if large:
        with tm('gpu_rows'):
            # GPU memory of the worst pose, measured: at the three widest poses (most Gaussians visible; every pose ranked on
            # every 8th Gaussian: a sample of every 10th pose missed the widest and a Campus pass ran out of memory), the
            # reference, then every run of the largest path holding as many of the visible Gaussians as any viewer can hold
            # (held_cap: what it received, at most its buffer; every visible one held did not fit 24 GB at Campus's widest
            # poses, more than any 1 GB buffer holds) and their metrics; with 15 % and 1 GB to spare for fragmentation
            g.drawn = drawn_mask(g)
            sample = SimpleNamespace(**{k: getattr(g, k)[::8].contiguous() for k in ('get_xyz', '_rotation', '_scaling', 'drawn')})
            wide = sorted((c for tp in by_path for _, c in cams[tp]), key=lambda c: int(touches_view(sample, c, W, H).sum()))[-3:]
            del sample
            most = max(len(jobs) for jobs in by_path.values())
            cap = n_scene if a.hold_all else max(held_cap(info[r][0], ud, info[r][1]['row_bytes'], n_scene) for jobs in by_path.values() for r, ud in jobs)
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            for c in wide:
                mask, vis, gt = reference(g, c, bg)
                metrics(gt, held_renders(gd, mask, c, bg, [(n_scene, torch.arange(min(len(vis), cap), device='cuda', dtype=torch.int32))] * most)[0], batch)
                del mask, vis, gt
            pose_gb = 1.15 * (torch.cuda.max_memory_allocated() - base) + 2**30
            kept = torch.cuda.memory_allocated() - base  # the rasterizer's work buffers, grown at these poses, stay allocated
            torch.cuda.empty_cache()
            spare = torch.cuda.mem_get_info()[0] + kept - pose_gb - a.leave_gb * 2**30
            # the decoded scene's geometry first: read for every visible Gaussian at every pose, in rows of 4-16 B, the slowest
            # reads from pinned RAM (Rubble: 70 ms a pose); then the original's colour rows, all or a cache of the recent views
            if gd is not g and spare > GEOMETRY_BYTES * n_scene:
                spare -= geometry_to_gpu(gd)
            g.get_features.use_gpu(spare)
            rows = g.get_features.gpu_rows
            print(f'GPU memory: {pose_gb / 2**30:.1f} GB for the widest pose (rasterizer buffers {kept / 2**30:.1f} GB), '
                  f'{spare / 2**30:.1f} GB for colour rows', flush=True)
    print(f'{time.time() - t0:.0f} s: original {src} ({rows / 1e6:.1f} M colour rows on the GPU{" as a cache" if rows < n_scene else ""}) and decoded {dp or src} '
          f'(geometry {"on the GPU" if not gd._ram else "in pinned RAM"}) loaded', flush=True)
    for tp, jobs in by_path.items():
        # buffer / whole-tile runs: held stretches instead of first arrival
        # a time as the index of the first pose due at or after it: time <= pose k's time <=> code <= k (inf: len(ts))
        ts = np.array([fi / a.fps for fi, _ in cams[tp]])
        dt = np.uint8 if len(ts) < 256 else np.int16

        pinned = []  # large scenes: each run's held stretches and arrival codes in pinned RAM, read by the GPU (on the GPU they grow
        # with the runs of a path: 15 Campus buffer runs ran out of GPU memory)

        def dev(x):
            if not large:
                return torch.as_tensor(x, device='cuda')
            pinned.append(torch.as_tensor(np.ascontiguousarray(x)))
            return mapped(pinned[-1])

        def code(x):
            return dev(np.searchsorted(ts, x, side='left').astype(dt))
        # held stretches as int32 Gaussian + from/until codes, 6 B a row
        ivs, arr, codes = [], [], []
        for r, ud in jobs:  # one run at a time, so only one run's CPU arrays exist at once
            t_iv = time.time()
            x = held_intervals(info[r][0], ud, info[r][1], info[r][2]) if (ud / 'evictions.csv').exists() or whole_tile(info[r][0], ud) else None
            arr.append(arrival_times(info[r][0], ud, info[r][1], info[r][2], n_scene, need_times=x is None))
            PROF['arrivals_read'] += time.time() - t_iv
            t_iv = time.time()
            ivs.append(None if x is None else (dev(x[0].astype(np.int32)), code(x[1]), code(x[2])))
            # arrival times as codes on the GPU, 1 B per Gaussian and run (8 B as float64 in RAM, gathered on the CPU per pose and run)
            codes.append(None if arr[-1][0] is None else code(arr[-1][0]))
            PROF['arrivals_codes'] += time.time() - t_iv
        t_iv = time.time()
        n_by = [None if c is None else np.cumsum(np.bincount(c.cpu().numpy(), minlength=len(ts) + 1)) for c in codes]  # Gaussians arrived by pose k
        if a.hold_all:
            ivs, codes = [None] * len(jobs), [torch.zeros(n_scene, dtype=torch.uint8, device='cuda')] * len(jobs)
            n_by = [np.full(len(ts) + 1, n_scene)] * len(jobs)
        PROF['arrivals_counts'] += time.time() - t_iv
        users = [int(ud.name.split('_')[1]) for _, ud in jobs]
        if frames:
            ref_path, ref_w, dist_w = writers.pop(tp)

        def score_pose(k, fi, cam):  # a function: every tensor of a pose is freed when it returns, before the next pose
            # allocates (render buffers stay in the caching allocator and are reused)
                t = fi / a.fps
                mask, vis, gt = reference(g, cam, bg)
                if frames:
                    with tm('frames_write'):
                        ref_w.stdin.write(to_rgb8(gt))
                held_at = []  # per run: (Gaussians held, their local positions in the view (ViewSubset order of vis) as int32)
                with tm('run_keep'):
                    for j, (r, ud) in enumerate(jobs):
                        if ivs[j] is None:
                            n = int(n_by[j][k])
                            keep = torch.nonzero(codes[j][vis] <= k, as_tuple=True)[0]
                        else:
                            gi, c0, c1 = ivs[j]  # held at pose k: from <= t < until
                            held = torch.zeros(n_scene, dtype=torch.bool, device='cuda')
                            held[gi[(c0 <= k) & (c1 > k)].long()] = True
                            n = int(held.sum())
                            keep = torch.nonzero(held[vis], as_tuple=True)[0]
                        held_at.append((n, keep.int()))
                imgs, unc, tim = held_renders(gd, mask, cam, bg, held_at)
                ps, ss, lp = metrics(gt, imgs, batch)
                with tm('rows_write'):
                    for j, (r, ud) in enumerate(jobs):
                        outs[r][1].writerow([users[j], fi, f'{t:.3f}', held_at[j][0], f'{arr[j][1](t) / 1e6:.2f}', f'{min(ps[j], 60.0):.3f}',
                                             f'{ss[j]:.4f}', f'{lp[j]:.4f}', f'{unc[j]:.5f}', f'{tim[j]:.2f}', len(vis), len(held_at[j][1])])
                if frames:
                    with tm('frames_write'):
                        for j, img in enumerate(imgs):
                            dist_w[j].stdin.write(to_rgb8(img))

        with tm('poses'):  # every pose of the path, the steps above included
            for k, (fi, cam) in enumerate(cams[tp]):
                score_pose(k, fi, cam)
        if frames:
            with tm('frames_close'):
                for pr in dist_w + [ref_w]:
                    pr.stdin.close()
                    assert pr.wait() == 0, 'ffmpeg failed'
            os.rename(str(ref_path) + '.partial', ref_path)
            for (r, _), u in zip(jobs, users):
                d = D(r) / fdir / f'viewer_{u}_dist.mkv'
                os.rename(str(d) + '.partial', d)
                ref = D(r) / fdir / f'viewer_{u}_ref.mkv'
                if ref != ref_path:
                    if ref.exists():
                        ref.unlink()
                    os.link(ref_path, ref)
                if a.vmaf_frames and done[r] + 1 == need[r]:
                    (D(r) / fdir / 'FRAMES_DONE').touch()  # edge/score_runs.py scores it
        for r, _ in jobs:
            done[r] += 1
            if done[r] == need[r]:
                outs[r][0].close()
                if have_q[r]:  # frames only: its quality.csv stays
                    (D(r) / 'quality.csv.partial').unlink()
                else:
                    (D(r) / 'quality.csv.partial').rename(D(r) / 'quality.csv')
                    write_scorer_json(D(r), covered=COVERED, every=a.every)
        for x in pinned:
            unmap(x)
        PROF['paths'] += time.time() - t_iv  # the whole path: what no step above covers shows as the difference
        print(f'{time.time() - t0:.0f} s: path {Path(tp).name}: {len(jobs)} runs scored', flush=True)
    usage = {'scene_rows': n_scene, 'runs': len(runs), 'paths': len(by_path), 'wall_s': round(time.time() - t0),
             'peak_rss_gb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
             'gpu_peak_gb': round(torch.cuda.max_memory_reserved() / 2**30, 2)}
    for r in (r for r in runs if not have_q[r]):  # what this scoring pass needed: edge/load_table.py
        f = D(r) / 'scorer.json'
        if f.exists():
            f.write_text(json.dumps({**json.loads(f.read_text()), 'pass_usage': usage}, indent=1))
    print('usage', json.dumps(usage), flush=True)
    if PROFILING:
        print('profile_s', json.dumps({k: round(v, 1) for k, v in PROF.items()}), flush=True)


if __name__ == '__main__':
    main()
