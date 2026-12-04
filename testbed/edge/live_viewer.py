"""Online viewer of a client-ranked run (`client -c client-ranked`, which itself does not render): runs next to the streaming
session, follows the client's arrivals.csv as it grows, and renders at every moment the pose of that moment from the
Gaussians that have arrived and been decoded by then. Nothing is read from a finished log and no reference is rendered.
What the viewer shows at time t is the last render that finished by t (render time included).

  python edge/live_viewer.py <run_dir> --user 0 --catalog data/<dataset> --out session_live.mp4      (gaussian_splatting env, one GPU)
Start it before the run (it waits for viewer_<u>/client.json); edge/oneshot.sh does with LIVE=1.
Writes <out> (800 px panels, 15 fps, HUD: time, Gaussians shown, MB received) and <run_dir>/viewer_<u>/live_frames.csv
(one row per render: pose frame, start and end time on the session clock, Gaussians held, render ms).
Decode: every object becomes visible `--decode-ms` after it arrived (SPZ decode of one object, measured by
edge/response_time.py decode).
"""
import argparse
import json
import subprocess
import sys
import time
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from eval_quality import CFG, load_camera_from_streaming_config, load_scene_lean, ply_header, render_img, ViewSubset, touches_view

FPS = 15


class Held:
    """Gaussians the viewer holds: arrivals.csv read incrementally, an object counts `decode_s` after its last byte."""

    def __init__(self, ud: Path, cj: dict, flat: np.ndarray, n_scene: int, decode_s: float):
        self.ud, self.cj, self.decode_s = ud, cj, decode_s
        self.flat = torch.as_tensor(flat, dtype=torch.long, device='cuda')
        self.mask = torch.zeros(n_scene, dtype=torch.bool, device='cuda')
        self.pos, self.rows_of, self.pending = 0, {}, []
        self.bytes = 0
        self.track_of = {}

    def _read(self):
        with open(self.ud / 'arrivals.csv', 'rb') as f:
            f.seek(self.pos)
            b = f.read()
        cut = b.rfind(b'\n') + 1  # whole lines only
        self.pos += cut
        for line in b[:cut].decode().splitlines():
            if line.startswith('t_s'):
                continue
            t, alias, obj, nbytes, rows = (line.split(',') + [''])[:5]
            self.pending.append((float(t) + self.decode_s, int(alias), int(obj), int(nbytes), rows))

    def update(self, now: float):
        """Apply what has arrived and been decoded by `now` (session clock)."""
        if (self.ud / 'tracks.csv').exists():
            for line in (self.ud / 'tracks.csv').read_text().splitlines()[1:]:
                k, _, alias, _ = line.split(',')
                self.track_of[int(alias)] = int(k)
        self._read()
        off, gpo = self.cj['index_offsets'], self.cj['gaussians_per_object']
        keep = []
        for ev in self.pending:
            t, alias, obj, nbytes, rows = ev
            k = self.track_of.get(alias)
            if t > now or k is None:
                keep.append(ev)
                continue
            n = int(rows) if rows else min(gpo, off[k + 1] - off[k] - obj * gpo)
            a = self.rows_of.get(k, 0)
            self.rows_of[k] = a + n
            lo, hi = off[k] + a, min(off[k] + a + n, off[k + 1])
            self.mask[self.flat[lo:hi]] = True
            self.bytes += nbytes
        self.pending = sorted(keep)  # still decoding, or the track not known yet


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('--user', type=int, required=True)
    p.add_argument('--catalog', type=Path, required=True, help='the dataset folder the client streams (run.json is written only at the end)')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--decode-ms', type=float, default=0.6)
    p.add_argument('--panel-px', type=int, default=800)
    p.add_argument('--ready-file', type=Path, help='created once the scene is loaded: the run starts its client after it')
    p.add_argument('--wait-s', type=float, default=900)
    a = p.parse_args()
    ud = a.run / f'viewer_{a.user}'
    cat = a.catalog
    cj = json.loads((cat / 'catalog.json').read_text())
    flat = np.load(cat / 'catalog.npz')['flat_indices']
    dp = cj.get('decoded_ply') or cj['source_ply']
    n_scene = ply_header(Path(dp))[1]
    W, H = CFG['render']['width'], CFG['render']['height']
    gd = load_scene_lean(dp)  # only the decoded scene lives on the GPU (Campus 13 GB), before the session: loading takes seconds
    if a.ready_file:
        a.ready_file.touch()
    t_wait = time.time()
    while not ((ud / 'client.json').exists() and (ud / 'trace_path').exists()):
        assert time.time() - t_wait < a.wait_s, f'no client.json in {ud} after {a.wait_s} s'
        time.sleep(0.05)
    time.sleep(0.2)
    t0 = json.loads((ud / 'client.json').read_text())['t0_epoch_ms'] / 1000
    assert time.time() - t0 < 1.0, 'the viewer was ready only after the session had started'
    tr = json.loads(Path((ud / 'trace_path').read_text().strip()).read_text())
    n_frames = len(tr['frames'])
    held = Held(ud, cj, flat, n_scene, a.decode_ms / 1e3)
    bg = torch.zeros(3, H, W, device='cuda')
    px = a.panel_px
    shown, log = [], open(ud / 'live_frames.csv', 'w')
    log.write('frame,t_start_s,t_end_s,n_gaussians,mb_received,render_ms\n')
    print(f'live viewer: scene {n_scene} Gaussians loaded, session starts in {t0 - time.time():.1f} s', flush=True)
    while True:
        now = time.time() - t0
        if now >= n_frames / FPS + 0.5:
            break
        f = int(now * FPS)
        if f < 0:
            time.sleep(0.01)
            continue
        f = min(f, n_frames - 1)
        held.update(now)
        cam = load_camera_from_streaming_config(dict(tr['frames'][f], camera_angle_x=tr['camera_angle_x']), width=W, height=H)
        with torch.no_grad():
            idx = held.mask.nonzero().squeeze(1)  # the test runs on what is held, not on the whole scene
            held_view = SimpleNamespace(get_xyz=gd._xyz[idx], _scaling=gd._scaling[idx], _rotation=gd._rotation[idx],
                                        get_opacity=torch.sigmoid(gd._opacity[idx]))
            m = torch.zeros(n_scene, dtype=torch.bool, device='cuda')
            m[idx[touches_view(held_view, cam, W, H)]] = True
            r = ViewSubset(gd, m, cam)
            img = render_img(r, cam, bg, torch.ones(r.n, device='cuda')) if r.n else bg
            img = F.interpolate(img[None], size=(px, px), mode='area')[0]
            frame = (img.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
        end = time.time() - t0
        n_held = int(held.mask.sum())
        shown.append((end, frame, n_held, held.bytes))
        log.write(f'{f},{now:.3f},{end:.3f},{n_held},{held.bytes / 1e6:.2f},{(end - now) * 1e3:.0f}\n')
        log.flush()
    log.close()
    # video: at every 1/15 s the last render that had finished
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 22)
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{px}x{px}', '-r', str(FPS),
                           '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', str(a.out)], stdin=subprocess.PIPE)
    j = 0
    for k in range(n_frames):
        t = k / FPS
        while j + 1 < len(shown) and shown[j + 1][0] <= t:
            j += 1
        if not shown or shown[0][0] > t:
            im = Image.new('RGB', (px, px))
            n_held, mb = 0, 0.0
        else:
            im = Image.fromarray(shown[j][1])
            n_held, mb = shown[j][2], shown[j][3] / 1e6
        ImageDraw.Draw(im).text((10, 10), f't = {t:5.1f} s   Gaussians shown {n_held / 1e6:5.2f} M   received {mb:6.1f} MB', fill=(255, 255, 0), font=font)
        ff.stdin.write(im.tobytes())
    ff.stdin.close()
    assert ff.wait() == 0
    print(f'{a.out}: {len(shown)} renders, {len(shown) / (n_frames / FPS):.1f} renders/s', flush=True)


if __name__ == '__main__':
    main()
