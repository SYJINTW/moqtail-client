"""Fault test of edge/check_priority.py on real recorded runs: every injected fault must FAIL, every run as recorded must
PASS. Run by hand after every change of the checker: python3 edge/test_check_priority.py
Faults (2026-11-16): delivery stalls (arrivals of a stretch with data held back 1 s or 2 s) on a 10-viewer 5G-trace run
and on fixed-cap runs, a third or a seventh of the deliveries lost, flipped priorities on client buffer runs and on a
10-viewer client-ranked 5G-trace run, and the relay applying no priority update for 1 s on a buffer run and on the
10-viewer client-ranked 5G-trace run (once where the RTT is low, once at a viewer's RTT spike). Only faults the
checker can see are tested (user 2026-11-16: no tests that cannot pass). Not detectable, measured on the 10-viewer runs
of the relay without GSO on viewer links (this fixture and the loss pilot's three peer-to-peer runs): a 2 s stall in
20-40 s fails on all 40 viewers, a 1 s stall on 8, 6, 4 and 7 of 10 (the drain allowance after a rate drop is uncertain
where BBR's sending rate lies between its estimate and the trace); a stall over less than 10 % of a viewer's Gaussians
passes the p90 (viewer 9, 26-31 s after its outage: 8.6 %), whatever its length. A server-ranked viewer on a reused
port whose client.json lacks its UDP port must be "not checked" in rate and fresh_order (bug 22), never judged. On a run
with the relay's received priorities (update_log.csv): applied judged against them passes, a relay frozen 1 s fails, and
without the log a client that timestamps a request after sending it fails; a trace replay 0.3 s behind fails trace
(bug 25), and so do steps the shaper refused; a change the client superseded before sending it passes. A server-ranked viewer whose selector had everything in view sent passes rate, and fails it with a seventh of
its deliveries lost (bug 28). On a 5G-trace run whose late groups waited on a full link (bug 29) fresh_order passes, and a 2 s
stall (the link idle) fails. A single-order viewer whose inversions were mostly data the relay resent after loss passes
urgent_first, and fails it from a send log without the resent bytes or with flipped priorities.
Each case runs on a copy; the recorded runs are never written."""
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_priority as cp  # noqa: E402
import check_run as cr  # noqa: E402
import tc_stats as tcs  # noqa: E402

G = Path(__file__).resolve().parents[1]
FIX = G / 'data/test_fixtures/check_priority'  # recorded runs, copied out of their check folders with the server logs they link to
TRACE = FIX / 'trace'  # 10 viewers, traces w0-w9, relay without GSO on every connection (bug 17, first build)
FIXED = [FIX / 'fixed_0',
         FIX / 'fixed_1']
BUFFER = [FIX / 'buffer_0',
          FIX / 'buffer_1']
APPLIED = FIX / 'applied'  # single-order, 10 viewers, w0-w9, loss 0.47 %, binaries moqtail-client 4009b46-dirty (bug 17's commit and the pre-review bug 19 change)
REUSED = FIX / 'reused'  # peer-to-peer, the server's second replay: each viewer port carried two connections (bug 22)
FULL = FIX / 'full'  # VCUTS, 10 viewers, w0-w9: viewer 0's queue after a drop from 125 to 3 Mbit/s drained on a full link (bug 29)
IDLE = FIX / 'idle'  # VCUTS, 10 viewers, w10-w19: viewer 14's selector had everything in view sent at 29-34 s and 38-41 s (bug 28)
RECEIVED = FIX / 'received'  # MoQSplat, 10 viewers, w10-w19, relay update_log.csv, trace replay on a shared lock (bugs 25, 26)
LOOP300 = FIX / 'loop300'  # Rubble single-order, 10 viewers, client.priority_loop_ms 300, relay update_log.csv with 14 columns; at a 0.3 s apply allowance viewers 1, 2, 4, 5, 6, 7, 9 fail urgent_first, at 0.5 s (loop + RTT + log period) only 4
CWND_CUT = FIX / 'cwnd_cut'  # viewer 85 at 7-9 s: BBR cut its window after a loss episode and the viewer received what cwnd / RTT allowed
RETRANSMIT = FIX / 'retransmit'  # committed relay, 6-column send_log
RESENT = FIX / 'resent'  # viewer 4: 13.4 % inverted, 9.3 % released, 6.3 % resent by the relay after loss
SERVER_STALL_S = 8.0  # IDLE viewer 14 (w14 about 100 Mbit/s): 0.78 of the allowance; 0.96, a pass, with each tick gap allowed one backlog (bug 28's first rule)
TRACE_STALLS = [(v, s) for v in range(10) for s in (1.0, 2.0) if (v, s) not in ((7, 1.0), (8, 1.0))]  # (viewer, seconds) that fresh_order catches in 20-40 s


def copy_run(run: Path, viewer: str, tmp: Path) -> Path:
    """run.json, config.yaml and one viewer folder copied; the server logs linked (read only)."""
    d = tmp / f'{run.parent.name}_{run.name}_{viewer}'
    d.mkdir()
    for f in ('run.json', 'config.yaml', 'tc_stats.log'):
        if (run / f).exists():
            shutil.copy(run / f, d / f)
    shutil.copytree(run / viewer, d / viewer)
    (d / 'server').symlink_to((run / 'server').resolve())
    return d


def stall(d: Path, viewer: str, s: float, t0=20.0, t1=40.0):
    """The delivery stops s seconds at t0: what arrived from t0 to t1 arrives s later, and the viewer's link (its shaper's
    sent counter in tc_stats.log) idles those s seconds, then sends what it sent before, s later."""
    a = pd.read_csv(d / viewer / 'arrivals.csv')
    m = (a['t_s'] > t0) & (a['t_s'] < t1)
    a.loc[m, 't_s'] += s
    a.sort_values('t_s', kind='stable').to_csv(d / viewer / 'arrivals.csv', index=False)
    log = d / 'tc_stats.log'
    run = cp.Run(d, d / viewer)
    port, _ = cp.viewer_port(run)
    if not log.exists() or port is None or 't0_epoch_ms' not in run.client_json:  # without them the checker has no link counters either
        return
    t_rel = float(run.client_json['t0_epoch_ms']) / 1e3
    lines, t, at = log.read_text().splitlines(), None, []
    for i, line in enumerate(lines):
        if re.fullmatch(r'\d+\.\d+', line):
            t = float(line) - t_rel
        elif t is not None and (q := next(tcs.qdiscs('\n'.join(lines[i:i + 3])), None)) and q[:2] == ('tbf', int(port)):  # either shaper layout
            at.append((i + 1, t, q[2]))
    ts, sent = np.array([x[1] for x in at]), np.array([x[2] for x in at], dtype=float)
    for i, t, _ in at:
        if t0 <= t <= t1 + s:
            new = int(np.interp(max(t - s, t0), ts, sent))
            lines[i] = re.sub(r'Sent \d+ bytes', f'Sent {new} bytes', lines[i])
    log.write_text('\n'.join(lines) + '\n')


def lose(d: Path, viewer: str, k: int):
    """Every k-th delivery from STEADY_FROM_S on is lost."""
    a = pd.read_csv(d / viewer / 'arrivals.csv')
    a[(a.index % k != 0) | (a['t_s'] < cp.STEADY_FROM_S)].to_csv(d / viewer / 'arrivals.csv', index=False)


def link_dir(dst: Path, src: Path, *skip: str):
    """dst as a folder of links to every entry of src but `skip`."""
    dst.mkdir()
    for f in src.iterdir():
        if f.name not in skip:
            (dst / f.name).symlink_to(f)


def relink_server(d: Path, *skip: str) -> Path:
    """The copy's server folder as links to every server log but `skip`; returns the recorded server folder."""
    srv = (d / 'server').resolve()
    (d / 'server').unlink()
    link_dir(d / 'server', srv, *skip)
    return srv


def freeze_relay(d: Path, viewer: str, t0: float, t1: float, receipt=False):
    """The relay applies none of the viewer's priority updates in [t0, t1) (as when it froze, bug 6): its send-log samples
    there keep each stream's priority from before t0. Only the viewer's own rows are kept (the check reads only those).
    receipt: the relay also reads none of them off its stream before t1 (update_log.csv rows of [t0, t1) logged at t1)."""
    srv = relink_server(d, 'send_log.csv', 'update_log.csv' if receipt else '')
    run = cp.Run(d, d / viewer)
    conn, _, _ = cp.viewer_connection(run)
    z = run.client_json['t0_epoch_ms']
    sl = cp.relay_log(srv / 'send_log.csv', ('ms', 'conn', 'track', 'quic', 'bytes'), -np.inf, np.inf)[conn].sort_values('ms', kind='stable')
    t = (sl['ms'] - z) / 1e3
    held = sl['quic'].where(t < t0).groupby(sl['track']).ffill()
    sl.loc[(t >= t0) & (t < t1), 'quic'] = held[(t >= t0) & (t < t1)]
    sl.dropna(subset=['quic']).astype({'quic': 'int64'}).to_csv(d / 'server' / 'send_log.csv', header=False, index=False)
    if receipt:
        u = cp.relay_log(srv / 'update_log.csv', ('ms', 'conn', 'track', 'priority'), -np.inf, np.inf)[conn]
        t = (u['ms'] - z) / 1e3
        u.loc[(t >= t0) & (t < t1), 'ms'] = z + int(t1 * 1e3)
        u.sort_values('ms', kind='stable').to_csv(d / 'server' / 'update_log.csv', header=False, index=False)


def server_stall(d: Path, viewer: str, t0: float, t1: float):
    """The server sends the viewer nothing in [t0, t1): no selector tick (t_client) and no arrival there."""
    sid = viewer.split('_')[1]
    srv = relink_server(d, 'edge')
    link_dir(d / 'server' / 'edge', srv / 'edge', 'selector')
    link_dir(d / 'server' / 'edge' / 'selector', srv / 'edge' / 'selector', f'ticks_{sid}.csv')
    k = pd.read_csv(srv / 'edge' / 'selector' / f'ticks_{sid}.csv')
    k[(k['t_client'] < t0) | (k['t_client'] >= t1)].to_csv(d / 'server' / 'edge' / 'selector' / f'ticks_{sid}.csv', index=False)
    a = pd.read_csv(d / viewer / 'arrivals.csv')
    a[(a['t_s'] < t0) | (a['t_s'] >= t1)].to_csv(d / viewer / 'arrivals.csv', index=False)


def late_replay(d: Path, viewer: str, s: float, t0=20.0):
    """The trace replay falls s seconds behind from trace time t0 on (shaper calls queued, bug 25)."""
    a = pd.read_csv(d / viewer / 'net_trace_applied.csv')
    a.loc[a['trace_s'] >= t0, 'wall_s'] += s
    a.to_csv(d / viewer / 'net_trace_applied.csv', index=False)


def refuse_steps(d: Path, viewer: str, t0=20.0, t1=25.0):
    """The shaper refused every try of the trace steps from t0 to t1: the link stayed at the rate before them."""
    a = pd.read_csv(d / viewer / 'net_trace_applied.csv', dtype={'applied_mbps': str})
    a.loc[(a['trace_s'] >= t0) & (a['trace_s'] <= t1), ['applied_mbps', 'tries']] = ['failed', 5]
    a.to_csv(d / viewer / 'net_trace_applied.csv', index=False)


def superseded(d: Path, viewer: str, t0=20.0, t1=30.0):
    """Between two changes of a track's priority one client loop apart (t0 to t1), the client decided a third value that
    the newer one replaced before it was sent (the client sends only the newest pending priority of a track): logged,
    never received."""
    p = pd.read_csv(d / viewer / 'priorities.csv').sort_values(['track', 't_s'], kind='stable')
    nxt = p.groupby('track')[['t_s', 'priority']].shift(-1)
    m = (p['t_s'] >= t0) & (p['t_s'] < t1) & (nxt['t_s'] - p['t_s'] <= 0.15) & (nxt['priority'] != p['priority'])
    extra = p[m].assign(t_s=(p['t_s'] + nxt['t_s'])[m] / 2, priority=lambda x: (x['priority'] + 128) % 256)
    pd.concat([p, extra]).sort_values('t_s', kind='stable').to_csv(d / viewer / 'priorities.csv', index=False)


def no_resent(d: Path, viewer: str):
    """The viewer's send-log rows as an older relay wrote them, without the resent bytes."""
    run = cp.Run(d, d / viewer)
    sl = cp.send_log(run, cp.viewer_connection(run)[0])
    relink_server(d, 'send_log.csv')
    sl.drop(columns='retx').to_csv(d / 'server' / 'send_log.csv', header=False, index=False)


def flip(d: Path, viewer: str):
    p = pd.read_csv(d / viewer / 'priorities.csv')
    p['priority'] = 255 - p['priority']
    p.to_csv(d / viewer / 'priorities.csv', index=False)


def drop_local_port(d: Path, viewer: str):
    cj = json.loads((d / viewer / 'client.json').read_text())
    del cj['local_port']
    (d / viewer / 'client.json').write_text(json.dumps(cj))


def loop_ms(d: Path, viewer: str, ms: int):
    """The run's config.yaml says the client loop was ms."""
    c = d / 'config.yaml'
    c.write_text(re.sub(r'priority_loop_ms: \d+', f'priority_loop_ms: {ms}', c.read_text()))


def uncap_cwnd(d: Path, viewer: str):
    """The relay's connection log without its congestion window: the allowance is the bandwidth estimate alone."""
    srv = relink_server(d, 'conn_log.csv')
    c = pd.read_csv(srv / 'conn_log.csv')
    c['cwnd_bytes'] = 1e12
    c.to_csv(d / 'server' / 'conn_log.csv', index=False)


def receipts_late(d: Path, viewer: str, ms: int):
    """The relay's update_log.csv stamps every receipt ms later (a log thread that wakes after the apply)."""
    srv = relink_server(d, 'update_log.csv')
    u = pd.concat(cp.relay_log(srv / 'update_log.csv', ('ms', 'conn', 'track', 'priority'), -np.inf, np.inf).values()).sort_values('ms', kind='stable')
    u = u.assign(ms=u['ms'] + ms)
    u.to_csv(d / 'server' / 'update_log.csv', header=False, index=False)


def status(d: Path, viewer: str, check: str):
    run = cp.Run(d, d / viewer)
    if check == 'fresh_order':
        return cp.check_fresh_order(run, {})['status']
    if check == 'rate':
        return cp.check_rate(run, cr, {})['status']
    if check == 'applied':
        return cp.check_applied(run)['status']
    if check == 'trace':
        return cp.check_trace(run)['status']
    return cp.check_urgent_first(run, {})['status']


def relay_log_rows():
    """relay_log over a 20 s window of LOOP300's 14-column update_log.csv (a pinned relay's stamps; the committed relay writes
    7) returns the same rows, per connection, as reading the whole file and cutting the window: nothing dropped as bad lines."""
    cols = ('ms', 'conn', 'track', 'priority')
    f = LOOP300 / 'server' / 'update_log.csv'
    full = pd.read_csv(f, header=None, names=list(cols), usecols=range(4))
    lo = full['ms'].min() + 10e3
    want = full[(full['ms'] >= lo) & (full['ms'] < lo + 20e3)]
    got = cp.relay_log(f, cols, lo, lo + 20e3)
    ok = sorted(got) == sorted(want['conn'].unique()) and all(g.equals(want[want['conn'] == c]) for c, g in got.items())
    print(f'{"ok  " if ok else "BAD "} relay_log window {len(want)} rows of {len(full)} (14 columns, 4 read): {sum(map(len, got.values()))} read')
    with tempfile.TemporaryDirectory() as t:  # the reviewed relay leaves seen_ms and sorted_ms empty for a subscription without an open stream
        g = Path(t) / 'update_log.csv'
        g.write_text('1000,5,a--t1,128,1001,1002,1003\n1001,5,a--t2,64,1001,,\n1002,6,a--t1,128,1002,,\n')
        r = cp.relay_log(g, cols, 0, 2000)
        ok2 = len(r[5]) == 2 and len(r[6]) == 1 and r[5]['priority'].tolist() == [128, 64]
    print(f'{"ok  " if ok2 else "BAD "} relay_log keeps update_log rows with empty seen_ms and sorted_ms')
    return (not ok) + (not ok2)


def receive_lag_start_up():
    """receive_lag on a synthetic viewer: a track's first request (its SUBSCRIBE) read by the relay 0.95 s after it is on time
    (start-up allowance, 10 viewers subscribing at once: 0.4-1.0 s measured, 2026-11-18 capacity pilot), 1.3 s after it late;
    a later update read 0.95 s after it is late (the allowance is for the first request only)."""
    from types import SimpleNamespace
    run = SimpleNamespace(link=None, apply_s=0.5, rj={}, client_json={}, srv=Path('/nonexistent'))
    req = pd.DataFrame({'t_s': [0.001, 0.001, 0.001, 5.0, 20.0], 'track': ['a', 'b', 'c', 'a', 'd'], 'priority': [10, 20, 30, 11, 40]})
    rc = pd.DataFrame({'t_s': [0.951, 1.301, 0.2, 5.95, 20.1], 'track': ['a', 'b', 'c', 'a', 'd'], 'priority': [10, 20, 30, 11, 40]})
    r = cp.receive_lag(run, req, rc)
    ok = r['changes'] == 4 and r['late'] == 2 and {e[1:] for e in r['examples']} == {('b', 20), ('a', 11)}
    print(f'{"ok  " if ok else "BAD "} receive_lag: first request read 0.95 s later on time, 1.3 s and a later update 0.95 s late: {r["late"]} late')
    return not ok


def tc_layouts():
    """edge/tc_stats.py reads a port's counters from both shaper layouts: a dump of the new one (gs<port> devices, copy of a
    real dump of port 4490 at 80 ms, 0.47 % loss, 120 Mbit/s, with two other devices around it) at two samples, and the same
    port in the old one (everything on lo, tbf handle port + 8192, netem handle port, both in hex). An absent port gives None."""
    def new(sent, nd, td, over, nb, tb):
        return ('qdisc noqueue 0: dev lo root refcnt 2 \n Sent 0 bytes 0 pkt (dropped 0, overlimits 0 requeues 0) \n backlog 0b 0p requeues 0\n'
                f'qdisc netem 1: dev gs4490 root refcnt 2 limit 100000 delay 80ms loss 0.47%\n Sent {sent} bytes 121845 pkt (dropped {nd}, overlimits 0 requeues 0) \n backlog {nb}b 764p requeues 0\n'
                f'qdisc tbf 2: dev gs4490 parent 1:1 rate 120Mbit burst 14985b lat 79ms \n Sent {sent} bytes 121845 pkt (dropped {td}, overlimits {over} requeues 0) \n backlog {tb}b 8p requeues 0\n'
                'qdisc netem 1: dev gs4491 root refcnt 2 limit 100000 delay 80ms\n Sent 5 bytes 1 pkt (dropped 0, overlimits 0 requeues 0) \n backlog 0b 0p requeues 0\n')
    old = ('qdisc htb 7: root refcnt 2 r2q 10 default 0x1 direct_packets_stat 0\n Sent 9 bytes 1 pkt (dropped 0, overlimits 0 requeues 0) \n backlog 0b 0p requeues 0\n'
           'qdisc netem 118a: parent 7:118a limit 100000 delay 80ms loss 0.47%\n Sent 700 bytes 5 pkt (dropped 9, overlimits 0 requeues 0) \n backlog 1b 1p requeues 0\n'
           'qdisc tbf 318a: parent 118a: rate 1500Kbit burst 14985b lat 79ms \n Sent 600 bytes 5 pkt (dropped 4, overlimits 3 requeues 0) \n backlog 178Kb 8p requeues 0\n')
    log = '10.500\n' + new(100, 5, 3, 7, 1000, 2000) + '11.500\n' + new(182014276, 2207, 1582, 635626, 1142910, 10458)
    ok = (tcs.log_counters(log, 'tbf', 4490) == [(10.5, 100, 3, 7, 2000, 120.0), (11.5, 182014276, 1582, 635626, 10458, 120.0)]
          and tcs.log_counters(log, 'netem', 4490)[1] == (11.5, 182014276, 2207, 0, 1142910, None)
          and tcs.counters(new(1, 1, 1, 1, 1, 1), 'tbf', 4491) is None and tcs.log_counters(log, 'tbf', 4492) == []
          and tcs.counters(old, 'tbf', 4490) == (600, 4, 3, 178 * 1024, 1.5) and tcs.counters(old, 'netem', 4490) == (700, 9, 0, 1, None)
          and tcs.counters(old, 'tbf', 4491) is None)
    print(f'{"ok  " if ok else "BAD "} tc_stats: port 4490 counters of the new and the old shaper layout, an absent port gives None')
    return not ok


def main():
    cases = []  # (name, run, viewer, check, fault or None, wanted status)
    for v in range(10):
        cases.append((f'trace viewer {v} as recorded', TRACE, f'viewer_{v}', 'fresh_order', None, cp.PASS))
        cases.append((f'trace viewer {v} as recorded', TRACE, f'viewer_{v}', 'rate', None, cp.PASS))
    for v, s in TRACE_STALLS:
        cases.append((f'trace viewer {v}, {s:.0f} s stall', TRACE, f'viewer_{v}', 'fresh_order', lambda d, w, s=s: stall(d, w, s), cp.FAIL))
    cases.append(('trace viewer 3, a third of the deliveries lost', TRACE, 'viewer_3', 'rate', lambda d, w: lose(d, w, 3), cp.FAIL))
    # a full link (the shaper's counters): its seconds after the drain allowance are the network's (bug 29); a stall idles
    # the link. Measured on FULL: 2 s stalls fail on 9 of 10 viewers (viewer 9: p90 0.6 s), 1 s stalls on 2 (0, 3); without
    # the full-link rule 10 and 5 of 9, and viewer 0 fails as recorded
    for v in (0, 3):
        cases.append((f'full-link viewer {v} as recorded', FULL, f'viewer_{v}', 'fresh_order', None, cp.PASS))
    for v in range(9):
        cases.append((f'full-link viewer {v}, 2 s stall', FULL, f'viewer_{v}', 'fresh_order', lambda d, w: stall(d, w, 2.0), cp.FAIL))
    # viewer 8 received the most of what was allowed (1.029), so a seventh lost fails on every viewer
    cases.append(('trace viewer 8, a seventh of the deliveries lost', TRACE, 'viewer_8', 'rate', lambda d, w: lose(d, w, 7), cp.FAIL))
    for run in FIXED:
        w = next(run.glob('viewer_*')).name
        cases.append((f'{run.parent.parent.name} {run.parent.name} as recorded', run, w, 'fresh_order', None, cp.PASS))
        cases.append((f'{run.parent.parent.name} {run.parent.name}, 1 s stall in 5-15 s (the bicycle run has its data by 20 s)', run, w,
                      'fresh_order', lambda d, w: stall(d, w, 1.0, 5.0, 15.0), cp.FAIL))
    for run in BUFFER:
        w = next(run.glob('viewer_*')).name
        cases.append((f'{run.parents[3].name} as recorded', run, w, 'urgent_first', None, cp.PASS))
        cases.append((f'{run.parents[3].name}, flipped priorities', run, w, 'urgent_first', flip, cp.FAIL))
        cases.append((f'{run.parents[3].name} as recorded', run, w, 'applied', None, cp.PASS))
        cases.append((f'{run.parents[3].name}, relay frozen 1 s', run, w, 'applied', lambda d, w: freeze_relay(d, w, 20.0, 21.0), cp.FAIL))
    for v in range(10):
        cases.append((f'client-ranked trace viewer {v} as recorded', APPLIED, f'viewer_{v}', 'applied', None, cp.PASS))
    cases.append(('client-ranked trace viewer 3, relay frozen 1 s', APPLIED, 'viewer_3', 'applied', lambda d, w: freeze_relay(d, w, 27.0, 28.0), cp.FAIL))
    for v in range(10):
        cases.append((f'client-ranked trace viewer {v} as recorded', APPLIED, f'viewer_{v}', 'urgent_first', None, cp.PASS))
    cases.append(('client-ranked trace viewer 4, flipped priorities', APPLIED, 'viewer_4', 'urgent_first', flip, cp.FAIL))
    # viewer 6's RTT spike: a window that widens around spikes would let this freeze pass
    cases.append(('client-ranked trace viewer 6, relay frozen 1 s at its RTT spike', APPLIED, 'viewer_6', 'applied',
                  lambda d, w: freeze_relay(d, w, 27.15, 28.15), cp.FAIL))
    # the apply allowance is one client loop of the run's config + RTT + log period: viewers 1, 2, 5, 6, 7, 9 inverted 5.5-7.3 % under a fixed 100 ms loop's allowance
    for v in range(10):
        cases.append((f'300 ms loop viewer {v} as recorded', LOOP300, f'viewer_{v}', 'urgent_first', None, cp.FAIL if v == 4 else cp.PASS))
    for v in (1, 9):
        cases.append((f'300 ms loop viewer {v}, config says a 100 ms loop', LOOP300, f'viewer_{v}', 'urgent_first', lambda d, w: loop_ms(d, w, 100), cp.FAIL))
    # QUIC sends lost data before new data (RFC 9000 13.3): the relay's resent bytes are no inversion, a flipped order still is
    cases.append(('resent viewer 4 as recorded', RESENT, 'viewer_4', 'urgent_first', None, cp.PASS))
    cases.append(('resent viewer 4, send log without resent bytes', RESENT, 'viewer_4', 'urgent_first', no_resent, cp.FAIL))
    cases.append(('resent viewer 4, flipped priorities', RESENT, 'viewer_4', 'urgent_first', flip, cp.FAIL))
    # the window per RTT caps the allowance after BBR cuts it; without the cap the viewer's shortfall is a fault
    cases.append(('cwnd-cut viewer 85 as recorded', CWND_CUT, 'viewer_85', 'rate', None, cp.PASS))
    cases.append(('cwnd-cut viewer 85, allowance without the window cap', CWND_CUT, 'viewer_85', 'rate', uncap_cwnd, cp.FAIL))
    # a server-ranked viewer whose selector had nothing left in view: its idle link is not a shortfall, a lost delivery is
    cases.append(('server-ranked viewer 14 with nothing left to send, as recorded', IDLE, 'viewer_14', 'rate', None, cp.PASS))
    cases.append(('server-ranked viewer 14 with nothing left to send, a seventh of the deliveries lost', IDLE, 'viewer_14', 'rate', lambda d, w: lose(d, w, 7), cp.FAIL))
    cases.append((f'server-ranked viewer 14, server stalled {SERVER_STALL_S:.0f} s from 15 s', IDLE, 'viewer_14', 'rate',
                  lambda d, w: server_stall(d, w, 15.0, 15.0 + SERVER_STALL_S), cp.FAIL))
    # the relay's received priorities (update_log.csv): judged against them, never against the client's request times
    for v in range(10, 20):
        cases.append((f'relay-received viewer {v} as recorded', RECEIVED, f'viewer_{v}', 'applied', None, cp.PASS))
        cases.append((f'relay-received viewer {v} as recorded', RECEIVED, f'viewer_{v}', 'trace', None, cp.PASS))
    # receipts stamped 3 ms after the apply (log stamp jitter, measured 1-2 ms) are not a late apply; the same stamps 3 ms later still pass
    for v in (11, 13):
        cases.append((f'relay-received viewer {v}, receipts stamped 3 ms late', RECEIVED, f'viewer_{v}', 'applied', lambda d, w: receipts_late(d, w, 3), cp.PASS))
    # the receipt-lag limit grows with the viewer's RTT (a full downlink queue delays the update itself); a relay that stalls reading for 1 s at a normal RTT (viewer 2: 0.09 s at 20-22 s) is not excused
    cases.append(('retransmit viewer 2, relay stalled 1 s before reading', RETRANSMIT, 'viewer_2', 'applied', lambda d, w: freeze_relay(d, w, 20.0, 21.0, receipt=True), cp.FAIL))
    # its client logs a request just after sending it: the relay applied it 0.3 ms before the logged time (19.2 s)
    cases.append(('relay-received viewer 13 without update_log.csv', RECEIVED, 'viewer_13', 'applied', lambda d, w: relink_server(d, 'update_log.csv'), cp.PASS))
    cases.append(('relay-received viewer 15, relay frozen 1 s', RECEIVED, 'viewer_15', 'applied', lambda d, w: freeze_relay(d, w, 20.0, 21.0), cp.FAIL))
    for v in (11, 13, 15):  # a stall before the relay reads its streams: the receipt comes late too
        cases.append((f'relay-received viewer {v}, relay stalled 1 s before reading', RECEIVED, f'viewer_{v}', 'applied',
                      lambda d, w: freeze_relay(d, w, 20.0, 21.0, receipt=True), cp.FAIL))
    cases.append(('relay-received viewer 12, trace replay 0.3 s behind from 20 s', RECEIVED, 'viewer_12', 'trace', lambda d, w: late_replay(d, w, 0.3), cp.FAIL))
    cases.append(('relay-received viewer 12, shaper refused the steps of 20-25 s', RECEIVED, 'viewer_12', 'trace', refuse_steps, cp.FAIL))
    cases.append(('relay-received viewer 14, superseded changes never sent (20-30 s)', RECEIVED, 'viewer_14', 'applied', superseded, cp.PASS))
    # a reused viewer port: without the client's UDP port the viewer's relay connection is not unique, so no verdict
    for check in ('fresh_order', 'rate'):
        cases.append(('reused-port server-ranked viewer 3 as recorded', REUSED, 'viewer_3', check, None, cp.PASS))
        cases.append(('reused-port server-ranked viewer 3, client.json without local_port', REUSED, 'viewer_3', check, drop_local_port, cp.NOT_CHECKED))
    bad = relay_log_rows() + receive_lag_start_up() + tc_layouts()
    with tempfile.TemporaryDirectory() as t:
        for i, (name, run, w, check, fault, want) in enumerate(cases):
            case_dir = Path(t) / str(i)
            case_dir.mkdir()
            d = copy_run(run, w, case_dir)
            if fault:
                fault(d, w)
            got = status(d, w, check)
            ok = got == want
            bad += not ok
            print(f'{"ok  " if ok else "BAD "} {check:12s} {name}: {got} (want {want})')
    print(f'{len(cases) + 4 - bad} of {len(cases) + 4} as wanted')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
