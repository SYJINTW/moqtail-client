"""Pass/fail checks of finished streaming runs (one viewer per run folder, edge/run_round.sh VIEWER_PATHS layout).
  python3 check_run.py <run dir> [...]   -> one CSV row per run on stdout (header first)
Columns:
  server_ready  server held everything before the viewer joined: server methods: edge READY and origin_fetch.csv has
                every tile of the catalog; client-ranked and MoQSplat: publisher READY (written only when the relay
                reports the last object of every track the catalog names; runs before 2026-12-01: the guard's READY)
  mb            payload MB (1e6 B) the viewer received in the 40 s session (arrivals.csv, t <= 40 s)
  first_s       time of the first object after the viewer started
  scene_mb      MB of the whole scene as this method sends it: SPZ-coded datasets: the catalog's coded bytes (canonical-D:
                divided by its 6 directions, the client takes one per tile); server methods with SPZ: the scene's
                single-order SPZ dataset + 4 B per Gaussian (row position) + 4 B per batch of 1024; raw: rows x row bytes
                (+ 4 per Gaussian for server methods)
  frac_window   mb / min(what the link allowed in (40 s - first_s), scene_mb); a method that has sent the whole scene
                counts as 1. Allowed = for a run with a network trace the integral of the applied rate (viewer_<u>/
                net_trace_applied.csv), otherwise the cap; times run.json `payload_share` (older runs: `relay_pace`), 0.95
                when run.json has none (Exp. 1 did not record it)
  frac_40s      mb / (what the link allowed in 40 s) (start-up latency included; below 1 once the scene is sent)
  bpg           bytes received per Gaussian received (payload, t <= 40 s)
  tick_max_ms, tick_p99_ms  Gaussian selector compute time per tick (selector/ticks_<p>.csv); empty for client-ranked
                methods and MoQSplat (no selector)
  prep_p99_ms   server time per tick from asking the selector until the batches are ready to write (edge_ticks_<p>.csv
                scheduler_ms + tile_wait_ms: selector round trip, then copying and SPZ coding the batches)
  ticks_over_tick  ticks whose selector compute or prep time exceeds the configured tick (config server.tick_s)
  write_p99_ms  server's per-tick write time of the batches (edge_ticks_<p>.csv), the symptom of load seen 2026-11-05
  q_rows        rows in quality.csv (75 expected: every 8th of 600 frames), q_nan rows with a missing metric
  psnr_mean, psnr_last, ssim_mean, lpips_mean
"""
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from methods import dataset, internal  # noqa: E402

PACE_WHEN_NOT_RECORDED = 0.95  # network.relay_pace (now payload_share) while Exp. 1 ran; run.json had no pace key then
SESSION_S = 40.0
TICK_MS = 1000 * float(subprocess.check_output(['python3', str(Path(__file__).resolve().parents[1] / 'config/cfg.py'), 'server.tick_s'], text=True))  # 600 frames at 15 fps (all Exp. 1 camera paths)
COLS = ['run', 'scene', 'method', 'mbps', 'server_ready', 'mb', 'scene_mb', 'bpg', 'first_s', 'frac_window', 'frac_40s', 'tick_max_ms',
        'tick_p99_ms', 'prep_p99_ms', 'ticks_over_tick', 'write_p99_ms', 'q_rows', 'q_nan', 'psnr_mean', 'psnr_last', 'ssim_mean',
        'lpips_mean']


def rows(p: Path):
    if not p.exists():
        return []
    return [r for r in csv.DictReader(open(p)) if None not in r.values()]  # last line may be cut at shutdown


def p99(v):
    v = sorted(v)
    return v[min(len(v) - 1, int(math.ceil(0.99 * len(v))) - 1)] if v else ''


def allowed_mb(rj: dict, vd: Path, t0: float, t1: float) -> float:
    """MB (1e6 B) of payload the link allowed between t0 and t1 s of the session: link rate (the applied trace, or the
    cap) x payload share. A trace step whose shaper call failed keeps the rate before it."""
    share = float(rj.get('payload_share', rj.get('relay_pace', PACE_WHEN_NOT_RECORDED)))
    applied = rows(vd / 'net_trace_applied.csv') if rj.get('net_trace') else []
    if applied:
        t, mbps = [], []
        for r in applied:
            try:
                m = float(r['applied_mbps'])
            except ValueError:
                m = mbps[-1] if mbps else 0.0
            t.append(float(r['trace_s'])); mbps.append(m)
        t.append(t1)
        return share * sum(m * max(0.0, min(b, t1) - max(a, t0)) for m, a, b in zip(mbps, t, t[1:])) / 8
    return float(rj['mbps']) * share / 8 * (t1 - t0)


def scene_bytes(rj: dict, cat: dict) -> float:
    """Bytes of the whole scene as the run's method sends it (column scene_mb)."""
    d = cat['n_layers'] if internal(rj['method']) == 'axis6' else 1  # VCUTS (Client): every Gaussian once per axis
    n = cat['index_offsets'][-1] / d
    if cat.get('coded_bytes'):
        return sum(cat['coded_bytes']) / d
    if rj.get('decoded_ply'):  # SPZ in the server: same per-Gaussian codec as the scene's SPZ datasets
        c = json.load(open(Path(rj['catalog']).parents[1] / dataset(rj['scene'], 'single_order', 'spz8-8').name / 'catalog.json'))  # ours' dataset
        return sum(c['coded_bytes']) + 4 * n + 4 * math.ceil(n / 1024)
    return n * (cat['row_bytes'] + (4 if rj['method'] in ('global', 'tile_partial', 'vd_lod') else 0))


def check(run: Path, vd: Path = None) -> dict:
    o = {c: '' for c in COLS}
    o['run'] = str(run)
    rj = json.load(open(run / 'run.json')) if (run / 'run.json').exists() else {}
    o.update(scene=rj.get('scene', ''), method=rj.get('method', ''), mbps=rj.get('mbps', ''))
    vds = sorted(run.glob('viewer_*'))
    if not rj or not vds:
        return o
    vd = vd or vds[0]
    sid = vd.name.split('_')[1]
    cat = json.load(open(rj['catalog']))
    srv = run / 'server'
    if rj['method'] in ('global', 'tile_partial', 'vd_lod'):
        fetched = {r['tile'] for r in rows(srv / 'edge' / 'origin_fetch.csv')}
        o['server_ready'] = int((srv / 'edge' / 'READY').exists() and len(fetched) == len(cat['index_offsets']) - 1)
        t = [float(r['compute_ms']) for r in rows(srv / 'edge' / 'selector' / f'ticks_{sid}.csv')]
        if t:
            o.update(tick_max_ms=max(t), tick_p99_ms=p99(t))
        et = rows(srv / 'edge' / f'edge_ticks_{sid}.csv')
        prep = [float(r['scheduler_ms']) + float(r['tile_wait_ms']) for r in et]
        o.update(write_p99_ms=p99([float(r['write_ms']) for r in et]), prep_p99_ms=round(p99(prep), 2) if prep else "",
                 ticks_over_tick=sum(x > TICK_MS for x in t) + sum(x > TICK_MS for x in prep))
    else:
        o['server_ready'] = int((srv / 'publisher' / 'READY').exists() or (srv / 'guard' / 'READY').exists())
    ar = [r for r in rows(vd / 'arrivals.csv') if float(r['t_s']) <= SESSION_S]
    if ar:
        mb = sum(int(r['bytes']) for r in ar) / 1e6
        ng = sum(int(r.get('rows') or r.get('count') or 0) for r in ar)
        first = min(float(r['t_s']) for r in ar)
        smb = scene_bytes(rj, cat) / 1e6
        o.update(mb=round(mb, 1), scene_mb=round(smb, 1), bpg=round(mb * 1e6 / ng, 2) if ng else '', first_s=round(first, 2),
                 frac_window=round(mb / min(allowed_mb(rj, vd, first, SESSION_S), smb), 4),
                 frac_40s=round(mb / allowed_mb(rj, vd, 0.0, SESSION_S), 4))
    q = rows(run / 'quality.csv')
    if q:
        bad = [r for r in q if any(r[k] in ('', 'nan') for k in ('psnr', 'ssim', 'lpips'))]
        ok = [r for r in q if r not in bad]
        o.update(q_rows=len(q), q_nan=len(bad))
        if ok:
            o.update(psnr_mean=round(sum(float(r['psnr']) for r in ok) / len(ok), 2), psnr_last=round(float(ok[-1]['psnr']), 2),
                     ssim_mean=round(sum(float(r['ssim']) for r in ok) / len(ok), 4),
                     lpips_mean=round(sum(float(r['lpips']) for r in ok) / len(ok), 4))
    return o


if __name__ == '__main__':
    w = csv.DictWriter(sys.stdout, COLS)
    w.writeheader()
    for a in sys.argv[1:]:
        w.writerow(check(Path(a)))
