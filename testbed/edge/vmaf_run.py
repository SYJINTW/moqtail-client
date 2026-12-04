"""VMAF of one scored run (CPU only): per viewer and evaluated frame, the received render against the full-model render at
the same pose, the same frames as quality.csv (edge/eval_scene.py --vmaf-frames writes them to <run_dir>/vmaf_frames/ as
lossless 8-bit video).

  python3 edge/vmaf_run.py <run_dir> [--threads 8] [--keep-frames]      (system python3; ffmpeg + /usr/local/bin/vmaf)
Writes <run_dir>/vmaf.csv: user, frame, vmaf (rows match quality.csv's user, frame). Then deletes vmaf_frames/ (about
0.1-0.3 GB per viewer; intermediate, not a result) unless --keep-frames.

Model: vmaf_v0.6.1 (libvmaf 3.x CLI), the default model, trained for 1080p at 3 screen heights. Frames are scored at their
native 1600x1600, no rescale: VMAF's features are computed at the input resolution, so the score reads as that viewing
condition applied to a 1600x1600 picture. Renders are float; VMAF sees them rounded to 8 bits and converted to yuv420p
(VMAF uses luma only), unlike PSNR / SSIM / LPIPS in quality.csv, which use the float renders.

Never during streaming: waits while a relay, origin-edge or client process runs on the machine, so it does not take CPU from
the server or relay. Run it under nice and taskset (edge/score_runs.py, the command that calls it).
"""
import argparse
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import pandas as pd


def streaming_active() -> str:
    """Name of what is streaming, or '' if nothing."""
    p = subprocess.run(['pgrep', '-lx', 'relay|origin-edge|client'], capture_output=True, text=True).stdout
    return p.strip().splitlines()[0] if p.strip() else ''


def wait_idle(poll_s: float = 30):
    while (what := streaming_active()):
        print(f'streaming on the machine ({what}); waiting', flush=True)
        time.sleep(poll_s)


def vmaf(ref: Path, dist: Path, threads: int, tmp: Path) -> pd.Series:
    for src, name in ((ref, 'ref'), (dist, 'dist')):  # the vmaf CLI reads y4m only
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-threads', str(threads), '-i', str(src), '-pix_fmt', 'yuv420p',
                        '-strict', '-1', str(tmp / f'{name}.y4m')], check=True)
    subprocess.run(['vmaf', '-q', '-r', tmp / 'ref.y4m', '-d', tmp / 'dist.y4m', '--model', 'version=vmaf_v0.6.1',
                    '--threads', str(threads), '--csv', '-o', tmp / 'vmaf.csv'], check=True, stdout=subprocess.DEVNULL)
    return pd.read_csv(tmp / 'vmaf.csv')['vmaf']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--keep-frames', action='store_true')
    a = p.parse_args()
    q = pd.read_csv(a.run / 'quality.csv')
    fd = a.run / 'vmaf_frames'
    rows = []
    for user, qu in q.groupby('user', sort=True):
        wait_idle()
        t0 = time.time()
        ref, dist = fd / f'viewer_{user}_ref.mkv', fd / f'viewer_{user}_dist.mkv'
        assert ref.exists() and dist.exists(), f'no frames for viewer {user}: rerun edge/eval_scene.py --vmaf-frames on {a.run}'
        with tempfile.TemporaryDirectory(dir=fd) as tmp:  # same disk as the run, not /tmp
            v = vmaf(ref, dist, a.threads, Path(tmp))
        assert len(v) == len(qu), f'viewer {user}: {len(v)} VMAF frames vs {len(qu)} rows in quality.csv'
        rows.append(pd.DataFrame({'user': user, 'frame': qu.frame.values, 'vmaf': v.round(3).values}))
        print(f'{a.run.name} viewer {user}: {len(v)} frames, mean VMAF {v.mean():.1f}, {time.time() - t0:.0f} s', flush=True)
    out = pd.concat(rows)
    out.to_csv(a.run / 'vmaf.csv.partial', index=False)
    (a.run / 'vmaf.csv.partial').rename(a.run / 'vmaf.csv')
    if not a.keep_frames:
        shutil.rmtree(fd)


if __name__ == '__main__':
    main()
