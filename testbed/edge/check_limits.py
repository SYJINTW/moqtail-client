"""What limited each viewer in each second of a run: the network trace, the method, or this machine's CPU.
Replaces the "received >= 95 % of the cap" rule for runs over network traces, where BBR cannot follow every step.
  python3 edge/check_limits.py <run dir> [...]   ->  <run dir>/limits.csv (per viewer and second), limits_summary.csv
Per viewer and second (edge/run_monitor.py, the viewer's net_trace_applied.csv):
  network  the viewer got at least NEAR_RATE of the trace's rate, or the trace is in an outage (under OUTAGE_MBPS), or the
           link was full: the shaper held packets back that second (overlimits grew) and its queue (tbf, without the
           packets held for the delay) was not empty at the end of it, i.e. the sender offered more than the link took
  machine  otherwise, if a process on the viewer's path (the viewer, its relay, and for server methods the sender
           and the Gaussian selector that ranks for the viewer) both waited for a core at least WAIT_ABS_S seconds per
           second (summed over its threads) and spent at least WAIT_MAX of its runnable time (on a core or waiting for one) waiting
  method   otherwise: the link had room, nothing waited for a CPU core, and the sender did not fill it
  not checked  the second's inputs are missing: no monitor sample of the port or of any process of the path near it, or
           the trace step in force failed to apply (applied_mbps "failed") or was not applied yet
A viewer is judged only in its own active span: from its first received data to the end of its session (client.json
t0_epoch_ms, or the replay's first apply time when the viewer wrote none, + run.json session_s), not over every row of its net_trace_applied.csv. The trace's rate (and delay) of a
second is the time-weighted value of the steps in force, each step from its real apply time (wall_s + call_ms / 1000);
trace_drift flags a second in which a step in force was applied more than DRIFT_S later than its place on the replay
schedule (first apply + trace_s).
shaper_ok per second: at every monitor sample in that second the shaper class's own rate (class_mbps) equals the rate
of the trace step the replay had applied by then (within 10 %); a run with a wrong shaper is not a valid run whatever its
other numbers.
Summary per viewer: share of its seconds and of the trace's MB in each cause (seconds_not_checked beside them); a viewer is trusted when its machine share and its not-checked share of seconds are at most MACHINE_MAX and its shaper was right.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from methods import client_ranked, selector_role  # noqa: E402

NEAR_RATE = 0.9
OUTAGE_MBPS = 1.0
WAIT_MAX = 0.10     # share of runnable time; to be set from idle-machine runs
WAIT_ABS_S = 0.05   # and at least this many seconds of waiting per second (a process that barely runs can have any share)
MACHINE_MAX = 0.05  # to be set from idle-machine runs
DRIFT_S = 0.2
MAX_GAP_S = 1.5     # a monitor sample must lie this close to a second's edge, else the second has no data
SUB = 20            # samples per second when averaging the trace's step function
TC_READ_S = 0.1     # the monitor reads the shaper class this long at most after its sample time


def per_second(df, key, cols, grid):
    """Cumulative counters of one key -> increments per second between the grid's points; NaN where the key's samples
    are further than MAX_GAP_S from either edge of the second."""
    d = df[df[key[0]] == key[1]].sort_values('t')
    n = len(grid) - 1
    if d.empty:
        return np.full((n, len(cols)), np.nan)
    v = np.stack([np.interp(grid, d.t, d[c].astype(float)) for c in cols], 1)
    near = np.array([np.abs(d.t.to_numpy() - g).min() <= MAX_GAP_S for g in grid])
    inc = np.diff(v, axis=0)
    inc[~(near[:-1] & near[1:])] = np.nan
    return inc


def role_sum(pr, pids, cols, grid):
    """Per-second increments of a role: its processes summed; NaN where no process has data."""
    parts = np.stack([per_second(pr, ('pid', p), cols, grid) for p in pids])
    return np.where(np.isnan(parts).all(0), np.nan, np.nansum(parts, 0))


def steps(ap):
    """(apply time, rate, delay) of every trace step; rate NaN for a step whose call failed."""
    when = ap.wall_s.to_numpy(float) + ap.call_ms.to_numpy(float) / 1e3
    rate = pd.to_numeric(ap.applied_mbps, errors='coerce').to_numpy(float)
    delay = pd.to_numeric(ap.delay_ms, errors='coerce').to_numpy(float)
    drift = when - (when[0] + ap.trace_s.to_numpy(float))
    return when, rate, delay, drift


def trace_per_second(ap, grid):
    """Time-weighted rate, delay and the worst step drift of the steps in force in each second of the grid; NaN rate
    when any part of the second has no applied step (before the first, or a failed one)."""
    when, rate, delay, drift = steps(ap)
    n = len(grid) - 1
    pts = grid[:-1, None] + (np.arange(SUB) + 0.5) / SUB
    k = np.searchsorted(when, pts, side='right') - 1  # step in force at each sample, -1 = none yet
    r = np.where(k >= 0, rate[np.maximum(k, 0)], np.nan)
    dl = np.where(k >= 0, delay[np.maximum(k, 0)], np.nan)
    dr = np.where(k >= 0, drift[np.maximum(k, 0)], 0.0)
    return r.mean(1), dl.mean(1), dr.max(1)


def shaper_per_second(d, ap, grid):
    """1 when the shaper class's rate at every monitor sample of a second equals the trace step in force at that sample
    (or a moment later: the class is read just after the sample time), 0 when one sample differs, NaN with none."""
    when, rate = steps(ap)[:2]
    t, c = d.t.to_numpy(float), d.class_mbps.to_numpy(float)

    def ok_at(x):
        k = np.searchsorted(when, x, side='right') - 1
        r = np.where(k >= 0, rate[np.maximum(k, 0)], np.nan)
        return np.abs(c - r) <= 0.1 * np.maximum(r, 1)  # NaN rate (no step yet, failed step): False

    good = ok_at(t) | ok_at(t + TC_READ_S)
    sec = np.searchsorted(grid, t, side='right') - 1
    out = np.full(len(grid) - 1, np.nan)
    for i in range(len(out)):
        m = sec == i
        if m.any():
            out[i] = float(good[m].all())
    return out


def check(run: Path):
    rj = json.loads((run / 'run.json').read_text())
    ports = [int(p) for p in rj['viewer_ports'].split()]
    first = int(rj.get('first_user', 0))
    session_s = float(rj.get('session_s', 40))
    edge_ports = rj['edge_relay_ports'].split()
    mon = run / 'monitor'
    pt, pr = pd.read_csv(mon / 'ports.csv'), pd.read_csv(mon / 'procs.csv')
    server = not client_ranked(rj['method'])
    rows = []
    for i, port in enumerate(ports):
        u = i + first
        vd = run / f'viewer_{u}'
        ap = pd.read_csv(vd / 'net_trace_applied.csv')
        cj = vd / 'client.json'  # server-ranked viewers before 2026-11-16 wrote none: t0 = the replay's first apply time, the trace's own clock
        t0 = json.loads(cj.read_text())['t0_epoch_ms'] / 1e3 if cj.exists() else steps(ap)[0][0]
        arr = vd / 'arrivals.csv'
        first_data = float(pd.read_csv(arr, usecols=['t_s']).t_s.min()) if arr.exists() else 0.0
        start = t0 + (0.0 if np.isnan(first_data) else first_data)
        n = max(int(np.floor(t0 + session_s - start)), 0)
        grid = start + np.arange(n + 1)
        rate, _, drift = trace_per_second(ap, grid)
        sent, over = per_second(pt, ('port', port), ['sent_bytes', 'overlimits'], grid).T if n else (np.zeros(0), np.zeros(0))
        d = pt[pt.port == port].sort_values('t')
        backlog = np.interp(grid[1:], d.t, d.backlog_bytes) if len(d) else np.full(n, np.nan)
        logged = len(d) and 'class_mbps' in d
        class_mbps = np.interp(grid[:-1] + 0.5, d.t, d.class_mbps) if logged else np.full(n, np.nan)
        shaper_ok = shaper_per_second(d, ap, grid) if logged else np.full(n, np.nan)  # nan: not logged
        relay = f'relay:{edge_ports[i // int(rj["users_per_edge"])]}'
        gpus = rj.get('gpu')  # a list since run_round.py starts one selector per GPU
        selector = selector_role(u % len(gpus) if isinstance(gpus, list) else 0)
        path = [r for r in [f'viewer_{u}', relay] + (['edge', selector] if server else []) if r in set(pr.role)]
        share, absolute = {}, {}
        for r in path:
            cw = role_sum(pr, pr[pr.role == r].pid.unique(), ['cpu_ns', 'wait_ns'], grid)
            share[r] = cw[:, 1] / np.maximum(cw.sum(1), 1)  # share of its runnable time spent waiting for a core
            absolute[r] = cw[:, 1] / 1e9                    # seconds waited per second
        wait = np.max(np.stack(list(share.values())), 0) if share else np.full(n, np.nan)
        wait_s = np.max(np.stack(list(absolute.values())), 0) if absolute else np.full(n, np.nan)
        got = sent * 8 / 1e6
        full = (over > 0) & (backlog > 0)
        network = full | (got >= NEAR_RATE * rate) | (rate < OUTAGE_MBPS)
        machine = (wait >= WAIT_MAX) & (wait_s >= WAIT_ABS_S)
        unknown = np.isnan(rate) | np.isnan(got) | np.isnan(wait) | np.isnan(wait_s)
        cause = np.where(network, 'network', np.where(unknown, 'not checked', np.where(machine, 'machine', 'method')))
        rows.append(pd.DataFrame({'viewer': u, 't_s': grid[:-1] - t0, 'trace_mbps': rate, 'got_mbps': got,
                                  'link_full': full, 'queue_bytes': backlog, 'class_mbps': class_mbps, 'shaper_ok': shaper_ok,
                                  'max_cpu_wait': wait, 'max_cpu_wait_s': wait_s, 'trace_drift': drift > DRIFT_S, 'cause': cause,
                                  **{f'wait_{r}': w for r, w in share.items()}}))
    L = pd.concat(rows)
    L.to_csv(run / 'limits.csv', index=False)
    causes = ('network', 'method', 'machine')
    S = L.groupby('viewer').apply(lambda d: pd.Series({
        **{f'seconds_{c}': (d.cause == c).mean() for c in causes},
        'seconds_not_checked': (d.cause == 'not checked').mean(),
        **{f'trace_mb_{c}': d.trace_mbps[d.cause == c].sum() / 8 for c in causes},
        'got_mb': d.got_mbps.sum() / 8, 'trace_mb': d.trace_mbps.sum() / 8,
        'seconds_trace_drift': d.trace_drift.mean(),
        'seconds_shaper_wrong': (d.shaper_ok == 0).sum() / d.shaper_ok.notna().sum() if d.shaper_ok.notna().any() else np.nan}),
        include_groups=False).reset_index()
    S['trusted'] = ((S.seconds_machine <= MACHINE_MAX) & (S.seconds_not_checked <= MACHINE_MAX)
                    & (S.seconds_shaper_wrong <= MACHINE_MAX))  # shaper rate not logged (NaN): not trusted
    S.insert(0, 'run', str(run))
    S.to_csv(run / 'limits_summary.csv', index=False)
    return S


if __name__ == '__main__':
    print(pd.concat([check(Path(a)) for a in sys.argv[1:]]).to_string(index=False))
