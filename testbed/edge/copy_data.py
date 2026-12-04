"""Copies what some scenes and methods stream and score from one data folder into another, self-contained: links are
followed (their targets copied, a dangling one skipped and listed) and every absolute path inside a copied JSON file that
points into the source is rewritten to the copy, so nothing of the source is read later.
  python3 edge/copy_data.py SRC DST --scenes campus --methods single_order vcuts [--trace-sets spline200_90s] [--coding spz8-8]
Per scene: each method's dataset folder (edge/methods.py dataset), ours' (single_order: every method's client buffer reads
its tile quality model), each file or folder a JSON at the top of a copied folder names inside SRC (scene for scoring,
decoded scene, tiling, tile quality models), the camera path sets data/traces/<scene>_<set>/; once: data/net_traces/.
An existing file of the same size is kept, so a second call only adds what is missing.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from methods import DATA, METHODS, dataset  # noqa: E402


def named_paths(folder, src):
    """Paths inside src that the JSON files at the top of folder name."""
    out = set()

    def walk(v):
        if isinstance(v, dict):
            v = list(v.values())
        if isinstance(v, list):
            for x in v:
                walk(x)
        elif isinstance(v, str) and v.startswith(str(src) + '/'):
            out.add(Path(v))
    for f in folder.glob('*.json'):
        walk(json.loads(f.read_text()))
    return out


def copy(p, src, dst, skipped):
    """p (inside src, links followed) to the same place under dst."""
    t = dst / p.relative_to(src)
    if p.is_dir():
        for q in p.iterdir():
            copy(q, src, dst, skipped)
    elif not p.exists():
        skipped.append(p)
    elif not (t.exists() and t.stat().st_size == p.stat().st_size):
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src', type=Path)
    ap.add_argument('dst', type=Path)
    ap.add_argument('--scenes', nargs='+', required=True)
    ap.add_argument('--methods', nargs='+', required=True, choices=sorted(METHODS))
    ap.add_argument('--trace-sets', nargs='+', default=['spline200_90s'])
    ap.add_argument('--coding', default='spz8-8')
    a = ap.parse_args()
    src, dst = a.src.resolve(), a.dst.resolve()
    folders = {src / dataset(s, m, a.coding).relative_to(DATA) for s in a.scenes for m in [*a.methods, 'single_order']}
    folders |= {src / 'traces' / f'{s}_{t}' for s in a.scenes for t in a.trace_sets} | {src / 'net_traces'}
    named = set().union(*(named_paths(f, src) for f in folders if f.is_dir()))
    skipped = []
    for p in sorted(folders | named):
        print(p.relative_to(src), flush=True)
        copy(p, src, dst, skipped)
    for f in dst.rglob('*.json'):  # paths written into the copy's files point into the copy
        s = f.read_text()
        if str(src) + '/' in s:
            f.write_text(s.replace(str(src) + '/', str(dst) + '/'))
    print(f'{len(skipped)} dangling links skipped', *skipped, sep='\n')


if __name__ == '__main__':
    main()
