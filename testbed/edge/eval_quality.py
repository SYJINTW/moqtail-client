"""Helpers of the scorer, imported by edge/eval_scene.py (the one scoring pass, driven by edge/score_runs.py),
edge/live_viewer.py, edge/offline_rd.py, edge/delay_stages.py and edge/response_time.py: reading a run's arrivals, what a
viewer held at time t (`received`, `load_run`), rendering a received/full pair (`render_pair`), the lossless frame writer.
Time base: frame i is due at i / 15 s after the viewer started its pose loop; arrivals are timed from just before it.
"""
import functools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

U = Path(__file__).resolve().parents[1] / 'third_party' / 'VCUTS'
for p in (U.parent / 'Frustum-for-3DGS', U.parent / 'GS-Interface', U):
    sys.path.insert(0, str(p))
import selection_core as sc  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'config'))
from cfg import CFG  # noqa: E402  (config/gsmoqt.yaml)

LARGE_SCENE = 15_000_000  # Gaussians; above (Rubble, Campus) colours stay in RAM and renders free GPU memory between views
from streaming_utils.camera_loader import load_camera_from_streaming_config  # noqa: E402
# low-memory loading and rendering: colour coefficients on the GPU once; only the Gaussians that touch the view are rendered
from lean_render import ViewSubset, load_scene_lean, ply_header, render_img, touches_view  # noqa: E402
from methods import client_ranked  # noqa: E402

G = Path(__file__).resolve().parents[1]


def read_arrivals(path: Path):
    """Per batch: t_us u64, count u32, count x u32 flat positions -> (batch end times s, positions in arrival order)."""
    b = path.read_bytes()
    times, chunks, i = [], [], 0
    while i + 12 <= len(b):
        t = int.from_bytes(b[i:i + 8], 'little')
        n = int.from_bytes(b[i + 8:i + 12], 'little')
        chunks.append(np.frombuffer(b, '<u4', n, i + 12))
        times.append(t / 1e6)
        i += 12 + 4 * n
    pos = np.concatenate(chunks) if chunks else np.zeros(0, '<u4')
    return np.array(times), np.cumsum([len(c) for c in chunks]).astype(np.int64), pos


def moqsplat_received(ud: Path, cj: dict, flat: np.ndarray):
    """MoQSplat run: per arrival time, the Gaussians fully received so far (each track is one layer PLY, sent in
    order; a row counts once all its bytes are in). Returns (times, function t -> flat positions)."""
    import pandas as pd
    tr = pd.read_csv(ud / 'tracks.csv')
    ar = pd.read_csv(ud / 'arrivals.csv')
    track_of = dict(zip(tr.track_alias, tr.track))
    ar['track'] = ar.track_alias.map(track_of)
    ar = ar.dropna(subset=['track']).sort_values('t_s')
    ar['cum'] = ar.groupby('track').bytes.cumsum()
    off, hdr, rb = cj['index_offsets'], cj['header_bytes'], cj['row_bytes']
    if 'rows' in ar and ar.rows.isna().any():  # the client leaves `rows` empty for an object that arrives before it knows
        gpo = cj.get('gaussians_per_object', 0)  # the object's track; from the catalog

        def count(r):
            k, o = int(r.track), int(r.object)
            if cj.get('coded_bytes'):
                return min(gpo, off[k + 1] - off[k] - o * gpo)
            return (r.bytes - (hdr[k] if o == 0 else 0)) // rb
        miss = ar.rows.isna()
        ar.loc[miss, 'rows'] = ar[miss].apply(count, axis=1)
    # logs carry the Gaussian count per arrival (`rows`) or only bytes
    has_rows = 'rows' in ar and ar.rows.notna().all()
    if has_rows:
        ar['cum_rows'] = ar.groupby('track').rows.cumsum()

    def rows_in(k, c):
        return int(c) if has_rows else max(0, int(c) - hdr[k]) // rb

    def at(t):
        last = ar[ar.t_s <= t].groupby('track')['cum_rows' if has_rows else 'cum'].max()
        parts = [np.arange(off[int(k)], off[int(k)] + min(rows_in(int(k), int(c)), off[int(k) + 1] - off[int(k)]))
                 for k, c in last.items()]
        nbytes = int(ar[ar.t_s <= t].bytes.sum())
        return (np.unique(flat[np.concatenate(parts)]) if parts else np.zeros(0, np.int64)), nbytes
    return at


@functools.lru_cache(maxsize=None)
def edge_git() -> str:
    """Git hash of this folder, '-dirty' if edited; once per process (edge/eval_scene.py asks before loading a scene:
    a process started from the loaded scorer cost about 5 s, Campus 2026-11-26)."""
    here = Path(__file__).resolve().parent
    git = lambda *a: subprocess.run(['git', '-C', str(here), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    h = git('log', '-1', '--format=%h', '--', '.') or 'unknown'
    return h + '-dirty' if git('status', '--porcelain', '--', '.') else h


def write_scorer_json(run_dir: Path, **settings) -> None:
    """scorer.json beside quality.csv: which scorer code and thresholds produced it (edge_git)."""
    (run_dir / 'scorer.json').write_text(json.dumps({'edge_git': edge_git(), **settings}, indent=1))


def whole_tile(run: dict, ud: Path) -> bool:
    """Whole-tile delivery: from the viewer's client.json (resolved flags); runs before it existed: run.json client_flags."""
    cj = ud / 'client.json'
    if cj.exists():
        return json.loads(cj.read_text()).get('delivery') == 'whole'  # server-ranked clients write no delivery
    return '--delivery whole' in run.get('client_flags', '')


def received(run: dict, ud: Path, cj: dict, flat: np.ndarray):
    """Function t -> (sorted source-PLY indices of the Gaussians the viewer held at t, bytes received by t)."""
    if client_ranked(run.get('method')):  # tracks of rows, logged per object
        assert not (ud / 'evictions.csv').exists() and not whole_tile(run, ud), \
            'client buffer / whole-tile run: score with edge/eval_scene.py'
        return moqsplat_received(ud, cj, flat)
    times, cum, pos = read_arrivals(ud / 'arrivals.bin')
    coded = bool(run.get('decoded_ply'))  # SPZ in the server: bytes on the wire are the coded ones, not rows x (row + 4)
    if coded:
        import pandas as pd
        ar = pd.read_csv(ud / 'arrivals.csv').sort_values('t_s')
        ar_t, ar_cum = ar.t_s.to_numpy(), ar.bytes.cumsum().to_numpy()

    def at(t):
        k = np.searchsorted(times, t, side='right')
        n = int(cum[k - 1]) if k > 0 else 0
        if coded:
            j = np.searchsorted(ar_t, t, side='right')
            return np.unique(flat[pos[:n]]), int(ar_cum[j - 1]) if j > 0 else 0
        return np.unique(flat[pos[:n]]), n * (cj['row_bytes'] + 4)
    return at


def load_run(run_dir: Path):
    run = json.loads((run_dir / 'run.json').read_text())
    assert 'catalog' in run, f'{run_dir}/run.json names no catalog (the old default data/<scene>_8x8x8 is archived)'
    cat = Path(run['catalog']).parent
    cj = json.loads((cat / 'catalog.json').read_text())
    flat = np.load(cat / 'catalog.npz')['flat_indices']
    # big scenes (Rubble 40 M, Campus 56 M Gaussians): colour coefficients stay in RAM so the original and the decoded scene
    # fit on one 24 GB GPU together (44 B per Gaussian on the GPU instead of 236); ViewSubset moves only the visible ones
    fd = 'cpu' if ply_header(Path(cj['source_ply']))[1] > LARGE_SCENE else 'cuda'
    g = load_scene_lean(cj['source_ply'], feats_device=fd)
    # SPZ-coded dataset: the received Gaussians are rendered with their decoded (lossy) values, ground truth stays the original
    dp = cj.get('decoded_ply') or run.get('decoded_ply')  # catalog: SPZ-coded cacheable datasets; run.json: SPZ in the server (per-view order)
    if dp:  # the decoded scene must hold the same Gaussians, row for row, as the scene the run streamed
        assert ply_header(Path(dp))[1] == ply_header(Path(cj['source_ply']))[1], f'decoded scene {dp} has another row count than {cj["source_ply"]}'
    gd = load_scene_lean(dp, feats_device=fd) if dp else None
    return run, cj, flat, (g, gd)


def render_pair(g, cj, idx, frame: dict, gd=None):
    """(render of the received subset, render of the full model) at one trace pose. gd: the decoded scene (same rows as g)
    when the dataset is coded; the subset is then rendered from it."""
    W, H = CFG['render']['width'], CFG['render']['height']
    cam = load_camera_from_streaming_config(frame, width=W, height=H)
    mask = touches_view(g, cam, W, H)
    r = ViewSubset(g, mask, cam)  # every catalog sends all 3 SH degrees
    bg = torch.zeros(3, H, W, device='cuda')
    gt = render_img(r, cam, bg, torch.ones(r.n, device='cuda'))
    if len(idx) == 0:
        return torch.zeros_like(gt), gt
    keep = r.local(torch.as_tensor(idx, device='cuda'))
    if gd is not None:
        del r
        r = ViewSubset(gd, mask, cam)  # same Gaussians as the full-model view, decoded values
    held = r.only(keep)  # idx unique: a repeated Gaussian would be drawn twice
    del r
    if g.get_xyz.shape[0] > LARGE_SCENE:  # Campus: the full view's rasterizer buffers (5 GB) back before the next render
        torch.cuda.empty_cache()
    return render_img(held, cam, bg, torch.ones(held.n, device='cuda')), gt


def frame_writer(path: Path, w: int, h: int, lossless=True):
    """ffmpeg process taking RGB24 frames on stdin, writing lossless FFV1 (yuv420p: the format VMAF reads; VMAF uses luma),
    or (lossless=False, demo videos) H.264 at CRF 16, a tenth of the bytes on the disk."""
    codec = ['ffv1'] if lossless else ['libx264', '-crf', '16', '-preset', 'fast']
    return subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
                             '-r', '15', '-i', '-', '-c:v', *codec, '-pix_fmt', 'yuv420p', '-threads', '2', '-f', 'matroska', str(path)],
                            stdin=subprocess.PIPE)


def to_rgb8(img: torch.Tensor) -> bytes:
    """(3, H, W) float render in [0, 1] -> RGB24 bytes, rounded as when saving a PNG."""
    return (img.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).contiguous().cpu().numpy().tobytes()
