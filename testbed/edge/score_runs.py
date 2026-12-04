"""Score streamed runs end to end: PSNR, SSIM, LPIPS (quality.csv), then VMAF (vmaf.csv). The one scoring command.
  python3 edge/score_runs.py <folder> ... --logs <dir> [--gpus 0 1 2] [--no-vmaf] [--jobs 4] [--every 8] [--marker PASSED] [--out <dir>]
(detached via systemd-run; a python3 of 3.9 or later with pyyaml and pandas: the gaussian_splatting one, config machine.python, is too old for edge/vmaf_run.py)

Two stages that run at the same time, so the frame videos (0.1-0.3 GB per viewer, deleted once scored) never pile up:
  1. GPU, with --gpus: every run with the marker file (--marker: PASSED = its priority check passed, DONE = every streamed
     run) and without quality.csv, or (VMAF on) without vmaf.csv and without vmaf_frames/FRAMES_DONE, goes into one
     edge/eval_scene.py pass per group of runs that share scene, decoded scene and camera paths (each path's references are
     rendered once for the group; runs of several experiments share a pass), one pass per GPU at a time. With VMAF on the pass
     also writes each run's vmaf_frames/ (edge/eval_scene.py --vmaf-frames).
  2. CPU VMAF (skipped by --no-vmaf): edge/vmaf_run.py per run with quality.csv as soon as its vmaf_frames/FRAMES_DONE exists,
     --jobs at once, 8 threads each, on cores 32-63 at nice 19, each waiting while anything streams (vmaf_run.wait_idle). A
     run whose vmaf.csv is newer than its quality.csv is skipped; so is any path with 'failed' in it.
Without --gpus: only the VMAF of runs whose frames exist. --out: a check, the runs untouched: every marked run is scored (none skipped)
and its outputs go to <dir>/<run path below the common folder of its pass> (eval_scene.py --out); the VMAF stage reads <dir>.
Logs: <logs>/score_<scene>_<start time>_<k>.log per pass, <logs>/score_status.log one line per pass (exit code, runs,
seconds), <logs>/vmaf/<run path>.log and <logs>/vmaf_status.log per run. The runs still without vmaf.csv at the end are
printed and make the exit code 1.
"""
import argparse
import json
import os
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

EDGE = Path(__file__).resolve().parent
sys.path[:0] = [str(EDGE), str(EDGE.parent / 'config')]
from cfg import CFG  # noqa: E402
from vmaf_run import wait_idle  # noqa: E402

PY = CFG['machine']['python']
CPU = ['nice', '-n', '19', 'taskset', '-c', '32-63']


def pass_key(r: Path):
    """Runs with the same key can share a pass (eval_scene.py asserts one scene and one decoded scene per pass)."""
    run = json.loads((r / 'run.json').read_text())
    cj = json.loads((Path(run['catalog']).parent / 'catalog.json').read_text())
    paths = tuple(sorted((ud / 'trace_path').read_text().strip() for ud in r.glob('viewer_*')))
    return run['scene'], cj.get('decoded_ply') or run.get('decoded_ply') or '', paths


def has_vmaf(r: Path) -> bool:
    v = r / 'vmaf.csv'
    return v.exists() and v.stat().st_mtime > (r / 'quality.csv').stat().st_mtime


def pass_groups(folders, marker: str, vmaf: bool, skip_done: bool = True) -> dict:
    """pass key -> runs that need a GPU pass: marked, and without quality.csv or (VMAF on) without vmaf.csv and frames."""
    groups = {}
    for f in folders:
        for d in sorted(f.rglob(marker)):
            r = d.parent
            if not skip_done or not (r / 'quality.csv').exists() or (vmaf and not (r / 'vmaf.csv').exists() and not (r / 'vmaf_frames' / 'FRAMES_DONE').exists()):
                groups.setdefault(pass_key(r), []).append(r)
    return groups


def vmaf_todo(folders) -> list:
    return [q.parent for f in folders for q in sorted(f.rglob('quality.csv')) if 'failed' not in str(q) and not has_vmaf(q.parent)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('folders', type=Path, nargs='+')
    p.add_argument('--logs', type=Path, required=True)
    p.add_argument('--gpus', type=int, nargs='*', default=[])
    p.add_argument('--no-vmaf', action='store_true')
    p.add_argument('--jobs', type=int, default=4, help='CPU VMAF runs at once')
    p.add_argument('--every', type=int, default=8, help='frames per viewer: every k-th trace frame')
    p.add_argument('--out', type=Path)
    p.add_argument('--marker', default='PASSED', help='DONE: every streamed run, whatever its checks')
    a = p.parse_args()
    vmaf = not a.no_vmaf
    groups = pass_groups(a.folders, a.marker, vmaf, a.out is None) if a.gpus else {}
    scored = [a.out] if a.out else a.folders  # where quality.csv and the frames are
    (a.logs / 'vmaf').mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%m%dT%H%M%S', time.gmtime())  # a later call must not overwrite this call's pass logs
    free = queue.Queue()
    for g in a.gpus:
        free.put(g)

    def score(k, item):
        (scene, _, _), runs = item
        gpu = free.get()
        t0 = time.time()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTORCH_CUDA_ALLOC_CONF='max_split_size_mb:512')
        with open(a.logs / f'score_{scene}_{stamp}_{k}.log', 'w') as log:
            rc = subprocess.call(['nice', '-n', '10', PY, str(EDGE / 'eval_scene.py'), '--every', str(a.every), *(['--vmaf-frames'] * vmaf), *(['--out', str(a.out)] if a.out else []), *map(str, runs)],
                                 stdout=log, stderr=subprocess.STDOUT, env=env)
        free.put(gpu)
        with open(a.logs / 'score_status.log', 'a') as s:
            s.write(f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} pass {k} {scene} gpu {gpu} exit {rc} '
                    f'({len(runs)} runs, {time.time() - t0:.0f} s): {runs[0]}\n')

    def run_vmaf(run):
        wait_idle()
        with open(a.logs / 'vmaf' / (str(run).strip('/').replace('/', '_')[-200:] + '.log'), 'w') as f:
            rc = subprocess.run([*CPU, sys.executable, str(EDGE / 'vmaf_run.py'), str(run), '--threads', '8'], stdout=f, stderr=subprocess.STDOUT).returncode
        with open(a.logs / 'vmaf_status.log', 'a') as s:
            s.write(f'{run} vmaf exit {rc} {datetime.now(timezone.utc):%FT%TZ}\n')

    with ThreadPoolExecutor(max(1, len(a.gpus))) as gpu_pool, ThreadPoolExecutor(a.jobs) as cpu_pool:
        passes = [gpu_pool.submit(score, k, item) for k, item in enumerate(groups.items())]
        started = set()
        while True:
            scoring = not all(f.done() for f in passes)  # read before the listing: runs finished meanwhile are seen on the last round
            if vmaf:
                for r in vmaf_todo(scored):
                    if r not in started and (r / 'vmaf_frames' / 'FRAMES_DONE').exists():
                        started.add(r)
                        cpu_pool.submit(run_vmaf, r)
            if not scoring:
                break
            time.sleep(20)
        for f in passes:
            f.result()
    missing = vmaf_todo(scored) if vmaf else []
    for r in missing:
        print(f'no vmaf.csv: {r}')
    sys.exit(1 if missing else 0)


if __name__ == '__main__':
    main()
