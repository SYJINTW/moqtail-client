"""Does the MoQ priority (and the QUIC rate) take effect in a finished streaming run? Every viewer of a run folder (viewer_<u>, u from run.json first_user; a run passes a check only if every viewer does).
  python3 edge/check_priority.py [--jobs N] <run dir> [...]   (--jobs: viewers in N processes) -> <run dir>/priority_check.json and priority_check.png per run;
                                                      one summary line per run; exit 1 if any check failed, else 2 if
                                                      any check could not be made ("not checked"), else 0.
Standard (.claude/priority_regression.md): QUIC's congestion control sets the rate; the relay applies the MoQ priority as
the client updates it, so what is urgent now is sent first, for every method, baselines included.

Checks (status pass | FAIL | not checked | n/a; a check whose inputs are missing is "not checked", never "pass"):
  applied      client-ranked: the relay sets each priority it receives as the QUIC priority. Inputs: viewer_<u>/
               priorities.csv, relay --send-log (server/send_log.csv, SEND_LOG=1), client.json t0_epoch_ms and local_port,
               the relay's connection names (server/relay_cache_stats/cache_sent.csv: connection id, relay port, peer
               address). The viewer's connection is the one the relay names with the viewer's relay port (run.json
               viewer_ports) and, when the port serves several viewers one after another, the client's local UDP port
               (client.json local_port = the peer's port): an exact key, never a time guess; no unique connection = not
               checked. A send-log sample (priority != 0: the stream is still open at the relay) from the viewer's start to
               its last requested priority must show the priority the relay received last before the previous send-log
               sample, or one received since (server/update_log.csv: the time the relay read the update off its stream;
               RECEIVED_S). And every requested change reaches the relay (`receive_lag`) within the window below +
               RECEIVE_EXTRA_S: the client's own congestion control can hold its updates (BBR's RTT probe, measured
               0.4 s on Campus), a relay stalled before reading them holds them longer, or never takes them.
               Runs without update_log.csv (before 2026-11-17): a priority requested in the previous `Run.apply_s` seconds (one
               client loop of the run's config.yaml + RTT + the 50 ms log period; the client's QUIC RTT at the sample or the next one it logs, where
               longer, `apply_window`), or logged up to CLIENT_LOG_S after the sample. The relay keeps sending after the
               viewer's session ends, when no request follows.
               FAIL unless every second from SETTLE_MAX_S on has at most 1 % of such mismatches (the settle time is
               reported) and no requested change reached the relay late or never.
  urgent_first client-ranked: (a) inversion share: per 0.5 s window, bytes received from a track while strictly more urgent
               requested tracks (more than PRIORITY_MARGIN better in every tick of the window) still had (after the window) more than the in-flight allowance (link rate x
               (queue + delay + 20 ms); with a network trace the highest rate and delay applied in the window and the
               second before it) left to send, less the bytes the client read beyond what reached its socket in the
               window (crossed the link earlier, `released_bytes`), and per track at most the bytes the relay resent
               after loss in the window or the one before (send_log.csv retx; QUIC sends lost data first, `resent_bytes`;
               not subtracted for a relay that did not log them, reported); FAIL above INVERSION_MAX. Needs priorities.csv (q_hat.csv prio only for
               rank-type delivery, where it is the request). (b) tiles touched vs complete while data is short, logged as a
               number, never a verdict (share delivery interleaves, about 0-0.3; rank and whole mostly do not, but
               under loss QUIC sends other streams while one waits for a retransmission, so a healthy lossy run looks
               interleaved too: a property of the method and the link, not of machine load); evaluated in the seconds the data is short: under half of the scene received and at least
               INTERLEAVE_MIN_OPEN tiles with q̂ > 0 incomplete (without q_hat.csv: under half of the scene); n/a when no
               such second exists (the whole scene, or everything the model wants, arrives early: a small view is completed
               and the rest of the scene is not wanted). MoQSplat's layered groups: (a) only.
  fresh_order  server-ranked (peer-to-peer, VCUTS): time from the pose behind a tick's ranking to the arrival of its
               Gaussians (client arrivals.csv group, edge_ticks pose_t): p90 <= (send_margin + 0.5) ticks (the server sends send_margin x one tick of link data per tick, so a tick drains over that long) + the path's own delay (server-relay and relay-client round trips, shaper queue / rate); trace runs: minus each group's drain allowance (drain_allowance: after a rate drop, data sent at the old rate drains at the new one; a loss adds QUIC's loss detection time), and after it the seconds the viewer's link was full (link_busy: the shaper sent at least BUSY_MIN of the trace's capacity; bug 29). Also: Gaussians written
               (edge_positions_<sid>.bin) vs arrived.
  rate         data received from STEADY_FROM_S on >= RATE_MIN of what the link allowed (check_run.py allowed_mb; trace runs: the slowest of the trace, the relay's QUIC estimate and, within DROP_RECENT_S of the shaper's loss episodes, its congestion window per RTT, link_allowed; scene size
               as the cap once everything is sent; client-ranked: only while the client had requested data not yet received;
               server-ranked: per selector tick at most what the server had sent and the viewer not yet received); with a rate trace the receive rate follows each step that lasts at least 1.5 s, measured 0.5-1.5 s after it.
               The whole-window fraction of check_run.py (the 98 % gate) is reported next to it.
  trace        trace runs: every step of the network trace is in force (its shaper call done) within TRACE_LATE_S of its
               trace time (net_trace_applied.csv; a step the shaper refused every try is never in force), up to the session
               end; a late replay stretches the trace, so the viewer saw another network than the other methods' viewers.
               n/a with fixed caps.
  unsubscribed client-ranked with the client buffer: bytes of an evicted (unsubscribed) track that arrive later than UNSUB_S
               after its eviction and before it is subscribed again, as a share of the data received since the first
               eviction; FAIL above UNSUB_LATE_MAX (the relay resets the track's data streams on unsubscribe).
  buffer       server-ranked with the client buffer (evictions.csv): (a, every viewer of the run) no kept Gaussian of a tile arrives inside the horizon
               (run.json client_horizon_s) after the tile's eviction; (b) after each eviction tick the Gaussians held are within the limit, and before it they pass the
               limit by no more than what arrived since the previous tick (buffer.csv over_limit_gaussians, arrivals.csv kept). Also reported: dropped share of the rows received
               (arrivals.csv `kept`; what the server sent before it knew of an eviction).
Thresholds are set from runs with today's code, see output/checks/2026-11-11_priority_regression/README.md.
"""
import csv
import functools
import json
import multiprocessing
import re
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from methods import client_ranked
from tc_stats import log_counters

G = Path(__file__).resolve().parents[1]

RECEIVED_S = 0.05  # update_log.csv: a received priority is in force by the next 50 ms send-log sample
RECEIVE_EXTRA_S = 0.2  # a request reaches the relay within apply_window + this: BBR's ProbeRTT holds the client's cwnd at 4 packets for 200 ms (bug 26)
RECEIPT_STAMP_S = 0.005  # for runs of relays before moqtail-client "Relay send log: a sample's time is read with its priorities": their send log stamped a sample before it read the priorities, so a sample shows a new priority up to this before its logged receipt (1-2 ms on 82 of 7,676 samples of one second, at times 7-12 ms); relays since stamp a receipt before the priority is set and a sample after it is read (400 viewers of output/checks/2026-12-02_send_log_stamp_exp4_campus judged the same with 0 here). A receipt lag is measured against it (viewer 7 start-up: 0.504 s against a 0.5 s limit)
CLIENT_LOG_S = 0.01  # the client logs a request to priorities.csv just after sending it (measured 0.3 ms)
APPLY_RTT_S = 0.15  # the RTT in Run.apply_s; check_applied puts the client's measured one in its place (apply_window)
LOOP_DEFAULT_S = 0.1  # the client loop of a run folder without config.yaml (every run before 2026-11-17 ran at 100 ms)
LOSS_TIME_THRESHOLD = 9 / 8  # RFC 9002 §6.1.2 kTimeThreshold: a datagram is declared lost at most this many RTTs after its send once a later one is acknowledged
APPLIED_MISMATCH_MAX = 0.01  # per second
SETTLE_MAX_S = 1.0  # one second of slack at the start; the relay applies updates at once also after 565 SUBSCRIBEs (Campus: settle 0 s)
WINDOW_S = 0.5
INVERSION_MAX = 0.05
PRIORITY_MARGIN = 8  # of 255: a tile model's priority moves by a few units from tick to tick, so closer values are a tie
INTERLEAVE_MIN_OPEN = 10  # the data is short only while at least this many tiles the tile quality model wants (q̂ > 0) are incomplete
BUSY_MIN = 0.9  # link_busy: a second in which the viewer's shaper sent this share of the trace's capacity (measured 0.94-1.03 on a full link, bug 29)
FRESH_EXTRA_TICKS = 0.5  # limit = (server.send_margin + this) ticks: the server hands the relay send_margin x one tick of link data per tick, so a tick's data drains over about send_margin ticks;
# the extra half tick is the pose age (pose_t overstates the decision time by up to one frame) and the 50 ms log/queue jitter. Set from today's runs (p90 0.55-0.68 s at tick 0.3 s, margin 2).
UNSUB_S = 0.3  # what is in flight when the client unsubscribes: RTT + link queue + the relay's handling
UNSUB_LATE_MAX = 0.01  # of the data received since the first eviction
RATE_MIN = 0.90  # of what the link allows from STEADY_FROM_S on (QUIC ramps up in the first seconds), set from today's runs
STEADY_FROM_S = 5.0
DROP_RECENT_S = 5.0  # BBR's window stays cut this long after a loss episode (RTT up to 3 s on Campus)
DROP_MIN_PKTS = 2000  # a loss episode: Campus peer-to-peer replay8 viewer 85 lost 2,000-7,000 packets a second at 3-13 s; the random loss of 0.47 % and a tbf overflow after a rate drop stay far below it. Set from today's runs: any value 1,000-5,000 with 5-10 s gives the same verdicts on the fixtures, 500 excuses a stalled viewer
STEP_TOLERANCE = 0.10
TRACE_LATE_S = 0.25  # a quarter of a 1 s trace step; a shaper call takes about 40 ms
FIRST_S = 1.0  # windows before this are start-up (SUBSCRIBEs still going out)

PASS, FAIL, NOT_CHECKED, NA = 'pass', 'FAIL', 'not checked', 'n/a'


def read_csv(p: Path):
    if not p.exists():
        return None
    try:
        d = pd.read_csv(p, on_bad_lines='skip')
    except pd.errors.EmptyDataError:
        return None
    return d if len(d) else None


def quic_to_moq_priority(q):
    """Inverse of the relay's compute_stream_priority (subscription.rs): the subscriber priority of a QUIC priority."""
    band = (np.asarray(q, dtype=np.int64) - np.iinfo(np.int32).min) // 65536
    return 255 - band // 256


def verdict(parts):
    """One status from the sub-results: FAIL if any failed, else not checked if any could not be made, else pass if any
    passed, else n/a. A part that could not be made never lets the others pass for it."""
    s = [p['status'] for p in parts]
    for status in (FAIL, NOT_CHECKED, PASS):
        if status in s:
            return status
    return NA


def viewer_dirs(path: Path):
    """viewer_<u> folders of a run in numeric order of u."""
    return sorted(path.glob('viewer_*'), key=lambda v: int(v.name.split('_')[1]) if v.name.split('_')[1].isdigit() else -1)


class Run:
    def __init__(self, path: Path, vd: Path = None):
        """The run as seen by one viewer folder (default: the first)."""
        self.path = path
        self.rj = json.load(open(path / 'run.json')) if (path / 'run.json').exists() else {}
        vds = viewer_dirs(path)
        self.vd = vd or (vds[0] if vds else None)
        self.sid = self.vd.name.split('_')[1] if self.vd else None
        self.first_user = int(self.rj.get('first_user', 0))
        self.method = self.rj.get('method', '')
        self.client_ranked = client_ranked(self.method)
        self.server_ranked = bool(self.method) and not self.client_ranked
        self.srv = path / 'server'
        cj = self.vd / 'client.json' if self.vd else None
        self.client_json = json.load(open(cj)) if cj and cj.exists() else {}
        self.delivery = self.client_json.get('delivery') or self._delivery_from_flags()
        self.mbps = float(self.rj.get('mbps', 0))
        self.queue_kb = float(self.rj.get('queue_kb') or 0)  # fixed byte queue; 0 = run.json before 2026-11-14: queue_ms of rate
        self.queue_ms = float(self.rj.get('queue_ms', 100))
        self.loop_s = self._loop_s()
        self.apply_s = self.loop_s + APPLY_RTT_S + RECEIVED_S  # a requested priority is in force at the relay within one client loop + RTT + the send-log period
        self.session_s = float(self.rj.get('session_s', 40))  # run.json before 2026-11-13 has none: 40 s paths
        if self.client_ranked:
            self.tracks = read_csv(self.vd / 'tracks.csv')  # track, name, track_alias, size_bytes (one row per answered request: a track requested again after a buffer eviction has several)
            if self.tracks is not None:
                self.tracks = self.tracks.drop_duplicates('track_alias').reset_index(drop=True)
            self.arr = read_csv(self.vd / 'arrivals.csv')  # t_s, track_alias, object, bytes, rows
        else:
            self.tracks, self.arr = None, read_csv(self.vd / 'arrivals.csv') if self.vd else None
        self.link = read_csv(self.vd / 'link_log.csv') if self.vd else None  # the client's QUIC counters every 50 ms

    def _loop_s(self):
        """The client loop of this run: its folder's config.yaml (the setting the run used), else LOOP_DEFAULT_S."""
        f = self.path / 'config.yaml'
        c = yaml.safe_load(open(f))['client'] if f.exists() else {}
        return float(c.get('priority_loop_ms' if self.client_ranked else 'pose_loop_ms', LOOP_DEFAULT_S * 1e3)) / 1e3

    def queue_bytes(self, mbps):
        return self.queue_kb * 1e3 if self.queue_kb else mbps * 1e6 / 8 * self.queue_ms / 1e3

    def _delivery_from_flags(self):
        f = self.rj.get('client_flags', '').split()
        return f[f.index('--delivery') + 1] if '--delivery' in f else ('moqsplat' if self.method == 'moqsplat' else '')

    def link_label(self):
        return self.rj.get('link_knowledge', 'not recorded (Exp. 1 era: full knowledge)')

    def requests(self):
        """(DataFrame t_s, track, priority, source name) of the priority in force per downloading track per tick."""
        p = read_csv(self.vd / 'priorities.csv')
        if p is not None:
            return p, 'priorities.csv'
        q = read_csv(self.vd / 'q_hat.csv')  # t_s,frame,tile,q_hat,prio,dir: the tile quality model's rank per tile
        if q is None or self.delivery == 'share':
            return None, 'none'  # under share the request is not the tile rank
        q = q.assign(track='tile_' + q['tile'].astype(str) + '_0_0_' + q['dir'].astype(str))
        return q.rename(columns={'prio': 'priority'})[['t_s', 'track', 'priority']], 'q_hat.csv prio (older run)'


def per_track_progress(run: Run, step=0.1):
    """Bytes received per track over time: (grid of times, names, size, cumulative bytes [time x track])."""
    tr, ar = run.tracks, run.arr
    names = tr['name'].tolist()
    idx = {a: i for i, a in enumerate(tr['track_alias'])}
    size = tr['size_bytes'].to_numpy(dtype=float)
    grid = np.arange(0, run.session_s + step, step)
    ar = ar[ar['track_alias'].isin(idx)]
    ti = ar['track_alias'].map(idx).to_numpy()
    tb = np.minimum((ar['t_s'].to_numpy() / step).astype(int), len(grid) - 1)
    inc = np.zeros((len(grid), len(names)))
    np.add.at(inc, (tb, ti), ar['bytes'].to_numpy(dtype=float))
    return grid, names, size, np.cumsum(inc, axis=0), inc


LOG_SLACK_MS = 10_000  # the relay's log threads append every 50 ms, each line stamped within that pass of its thread: lines are in time order to within this


def log_offset(f, ms):
    """Byte offset in a relay log at or before its first line stamped ms (bisection on the line times)."""
    lo, hi = 0, f.seek(0, 2)
    while hi - lo > 1 << 20:
        mid = (lo + hi) // 2
        f.seek(mid)
        f.readline()
        try:
            t = float(f.readline().split(b',', 1)[0])
        except ValueError:
            t = ms
        lo, hi = (mid, hi) if t < ms - LOG_SLACK_MS else (lo, mid)
    return lo


@functools.cache
def relay_log(path: Path, cols: tuple, lo_ms: float, hi_ms: float):
    """A relay log of the whole server (every replay's viewers: send_log.csv reaches 50 M rows), read once per check and
    only around [lo_ms, hi_ms): its rows in that window, by connection. Only the first len(cols) fields of a row are read, so a log whose rows grew stamps (update_log.csv: 4 fields before 2026-11-17, 7 in the committed relay with seen_ms and sorted_ms empty for a subscription without an open stream, 14 in a pinned one) is read whole; cols must not exceed the narrowest row."""
    keep = []
    with open(path, 'rb') as f:
        if off := log_offset(f, lo_ms):
            f.seek(off)
            f.readline()  # the rest of a cut line
        else:
            f.seek(0)
        for c in pd.read_csv(f, header=None, names=list(cols), usecols=range(len(cols)), on_bad_lines='skip', chunksize=500_000):
            c['ms'] = pd.to_numeric(c['ms'], errors='coerce')
            keep.append(c[(c['ms'] >= lo_ms) & (c['ms'] < hi_ms)])
            if c['ms'].min() > hi_ms + LOG_SLACK_MS:
                break
    return dict(list(pd.concat(keep).groupby('conn'))) if keep else {}


SEND_LOG_COLS = ('ms', 'conn', 'track', 'quic', 'bytes', 'retx')  # retx: bytes QUIC resent after loss, cumulative per stream (relays since 2026-11-17)


def send_log(run: Run, conn):
    """The viewer connection's send-log rows, with retx only where the relay logged it (older relays write 5 fields)."""
    with open(run.srv / 'send_log.csv') as f:
        n = len(f.readline().split(','))
    return conn_rows(run, 'send_log.csv', SEND_LOG_COLS[:n], conn)


def conn_rows(run: Run, name: str, cols: tuple, conn):
    """This run's rows of relay connection conn in the server's log `name`: from 5 s before the first viewer's t0 to
    30 s after the last viewer's session."""
    t0 = [json.load(open(v / 'client.json')).get('t0_epoch_ms') for v in viewer_dirs(run.path) if (v / 'client.json').exists()]
    t0 = [t for t in t0 if t]
    lo, hi = (min(t0) - 5e3, max(t0) + (run.session_s + 30) * 1e3) if t0 else (-np.inf, np.inf)
    return relay_log(run.srv / name, cols, lo, hi).get(conn, pd.DataFrame(columns=list(cols)))


def viewer_port(run: Run):
    """(the viewer's relay port from run.json viewer_ports, '') or (None, reason)."""
    ports = run.rj.get('viewer_ports', '').split()
    if not ports:
        return None, 'missing: run.json viewer_ports'
    i = int(run.sid) - run.first_user if run.sid.isdigit() else -1
    port = ports[0] if len(ports) == 1 else ports[i] if 0 <= i < len(ports) else None
    return (port, '') if port else (None, f'run.json viewer_ports {ports} (first_user {run.first_user}) has no port for viewer {run.sid}')


def viewer_connection(run: Run):
    """(relay connection id of this run's viewer, reason it could not be told, its peer address). The relay names every
    connection by its relay port and peer address (cache_sent.csv); the viewer's port is in run.json, its UDP port in
    client.json. The relay may give a later connection the same id (quinn's stable_id), so the peer goes with it."""
    names = run.srv / 'relay_cache_stats' / 'cache_sent.csv'
    port, why = viewer_port(run)
    if not names.exists() or port is None:
        return None, why or 'missing: server/relay_cache_stats/cache_sent.csv', None
    c = pd.read_csv(names, usecols=['connection_id', 'relay_port', 'peer'], dtype=str)
    log = run.srv / 'conn_log.csv'  # cache_sent.csv is the relay's last snapshot: a later viewer that got the same connection id replaced this one there
    if log.exists():
        c = pd.concat([c, pd.read_csv(log, usecols=['connection', 'local_port', 'peer'], dtype=str)
                       .rename(columns={'connection': 'connection_id', 'local_port': 'relay_port'})])
    c = c.drop_duplicates()
    c = c[c['relay_port'] == port]
    local = run.client_json.get('local_port')
    if local is not None:
        c = c[c['peer'].str.endswith(f':{local}')]
    if len(c) == 1:
        return int(c['connection_id'].iloc[0]), '', c['peer'].iloc[0]
    return None, (f'{len(c)} relay connections on port {port}' + ('' if local is not None else ' and client.json has no local_port')
                  + ': the viewer\'s connection is not unique'), None


def apply_window(run: Run):
    """run.apply_s with the client's QUIC RTT around time t (link_log.csv) in place of the fixed-cap RTT, never below
    run.apply_s: the client's updates reach the relay only as fast as its own congestion window lets them, and on a 5G
    trace a rate drop that meets BBR's RTT probe holds that window at a few packets for 0.5-1 s of RTT (measured, bug 15
    probe). The RTT logged at t or the next logged RTT that differs from it, whichever is larger: quinn changes its RTT
    only on an ACK (quinn-proto paths.rs `RttEstimator::update`), so an unchanged value means no ACK came, and the first
    new one carries the delay of the packets that were in flight (bug 18: 261.09 ms logged unchanged for 0.5 s at an
    update that took 0.55 s, then 397 ms)."""
    link = run.link
    if link is None or 'rtt_ms' not in link:
        return lambda t: run.apply_s
    lt, rtt = link['t_s'].to_numpy(), link['rtt_ms'].to_numpy(dtype=float) / 1e3
    new = np.flatnonzero(np.diff(rtt) != 0) + 1  # rows where the RTT changed
    if len(new):
        j = np.searchsorted(new, np.arange(len(rtt)), side='right')  # the next change after each row
        rtt = np.maximum(rtt, np.where(j < len(new), rtt[new[np.minimum(j, len(new) - 1)]], rtt))
    return lambda t: max(run.apply_s, run.apply_s - APPLY_RTT_S + rtt[max(np.searchsorted(lt, t, side='right') - 1, 0)])


def check_applied(run: Run):
    """The relay's QUIC priority per send-log sample vs the priorities the relay received (update_log.csv), else the
    client requested."""
    out = {'status': NOT_CHECKED, 'inputs': 'priorities.csv, server/send_log.csv, client.json t0_epoch_ms'}
    req = read_csv(run.vd / 'priorities.csv')
    sl_path = run.srv / 'send_log.csv'
    t0 = run.client_json.get('t0_epoch_ms')
    if req is None or not sl_path.exists() or t0 is None:
        out['reason'] = 'missing: ' + ', '.join(n for n, ok in [('priorities.csv', req is not None), ('send_log.csv', sl_path.exists()),
                                                              ('client.json t0_epoch_ms', t0 is not None)] if not ok)
        return out
    conn, why, _ = viewer_connection(run)
    if conn is None:
        return out | {'reason': why}
    sl = send_log(run, conn)
    sl = sl.assign(track=sl['track'].str.replace(r'^.*--', '', regex=True))
    sl = sl[sl['track'].isin(set(req['track']))]
    if sl.empty:
        return out | {'reason': f'send_log.csv has no sample of connection {conn}'}
    sl = sl.assign(t=(sl['ms'] - t0) / 1e3, moq=quic_to_moq_priority(sl['quic']))
    sl = sl[(sl['t'] >= 0) & (sl['t'] <= req['t_s'].max())]
    # 0 = a stream the relay already closed (all handed to QUIC); relays since bug 15's fix drop the row with the
    # stream, so samples_closed is near 0 in their runs
    open_rows = sl[sl['quic'] != 0]
    received = run.srv / 'update_log.csv'
    late_ok = True
    if received.exists():  # judged from the relay's receipt, so the client's uplink (its congestion control) is not counted against the relay
        rc = conn_rows(run, 'update_log.csv', ('ms', 'conn', 'track', 'priority'), conn).assign(track=lambda d: d['track'].str.replace(r'^.*--', '', regex=True), t_s=lambda d: (d['ms'] - t0) / 1e3)
        against, win, late = rc[rc['t_s'] >= 0], lambda t: RECEIVED_S, RECEIPT_STAMP_S  # rows before t0: an earlier connection with the same id
        out['against'] = 'update_log.csv (priorities as the relay received them)'
        out['receive'] = receive_lag(run, req, against)
        late_ok = out['receive']['late'] == 0 and out['receive']['never'] == 0
    else:  # runs before 2026-11-17: what the client requested, allowing its RTT
        against, win, late = req, apply_window(run), CLIENT_LOG_S
        out['against'] = 'priorities.csv (priorities as the client requested them)'
    by_track = {k: g.sort_values('t_s') for k, g in against.groupby('track')}
    rows, worst = [], []
    for k, g in open_rows.groupby('track'):
        r = by_track.get(k)
        if r is None:
            continue
        rt, rp = r['t_s'].to_numpy(), r['priority'].to_numpy()
        for t, m in zip(g['t'].to_numpy(), g['moq'].to_numpy()):
            # incl. the value in force at the window start, and a request the client logged just after the sample
            lo, hi = max(np.searchsorted(rt, t - win(t), side='right') - 1, 0), np.searchsorted(rt, t + late, side='right')
            ok = bool(hi > lo and m in set(rp[lo:hi]))
            rows.append((t, not ok))
            if not ok:
                worst.append((round(float(t), 2), k, int(m), int(rp[max(hi - 1, 0)])))
    d = pd.DataFrame(rows, columns=['t', 'bad'])
    if len(d) < 50:
        return out | {'reason': f'only {len(d)} send-log samples of open streams'}
    per_s = d.groupby(d['t'].astype(int))['bad'].agg(['mean', 'size'])
    per_s = per_s[per_s['size'] >= 20]
    if per_s.empty:
        return out | {'reason': 'no second with 20 or more send-log samples of open streams'}
    bad_s = per_s.index[per_s['mean'] > APPLIED_MISMATCH_MAX]
    settle = float(bad_s.max() + 1) if len(bad_s) else 0.0  # from here on every second matches
    out.update(samples_open=len(d), samples_closed=int((sl['quic'] == 0).sum()), mismatch_share_all=round(float(d['bad'].mean()), 4),
               mismatch_share_after_settle=round(float(d[d['t'] >= settle]['bad'].mean()), 4), settle_s=settle, settle_max_s=SETTLE_MAX_S,
               examples=worst[:5])
    out['status'] = PASS if settle <= SETTLE_MAX_S and late_ok else FAIL
    return out


def relay_rtt(run: Run):
    """(times s, smoothed RTT s) of the viewer's connection at the relay (conn_log.csv, client clock), or None without them. quinn
    acknowledges whatever the relay application does, so a stalled relay does not grow it."""
    conn, _, peer = viewer_connection(run)
    t0 = run.client_json.get('t0_epoch_ms')
    if conn is None or t0 is None or not (run.srv / 'conn_log.csv').exists():
        return None
    c = pd.read_csv(run.srv / 'conn_log.csv', usecols=['epoch_ms', 'connection', 'peer', 'rtt_ms'])
    c = c[(c['connection'] == conn) & (c['peer'] == peer)].sort_values('epoch_ms')
    return ((c['epoch_ms'].to_numpy() - t0) / 1e3, c['rtt_ms'].to_numpy(dtype=float) / 1e3) if len(c) else None


def receive_lag(run: Run, req, rc):
    """Every priority change the client requested (priorities.csv, a track's first row included) against the relay's
    receipt of it (update_log.csv, the time the relay read it off its stream; the relay reads its control messages one
    after another, so that time includes its handling of the previous one): already in force at the relay, or received
    later with that priority or a later change of the track. Late: after apply_window (the largest RTT of the viewer's connection at the relay from the request to the receipt, relay_rtt, where logged) + RECEIVE_EXTRA_S; never: not received by the session end (the
    last second excluded: the client stops then). A relay stalled before reading its stream shows here."""
    req = req.sort_values(['track', 't_s'], kind='stable')
    chg = req[req['priority'] != req.groupby('track')['priority'].shift()][['t_s', 'track', 'priority']]
    chg = chg.sort_values('t_s', kind='stable').assign(i=lambda d: np.arange(len(d)), t_req=lambda d: d['t_s'] - CLIENT_LOG_S)
    rcv = rc[['t_s', 'track', 'priority']].rename(columns={'t_s': 't_rcv'}).sort_values('t_rcv')
    now = pd.merge_asof(chg, rcv.rename(columns={'t_rcv': 't_req', 'priority': 'in_force'}), on='t_req', by='track',
                        direction='backward', allow_exact_matches=False).sort_values('i')
    later = pd.merge_asof(chg, rcv, left_on='t_req', right_on='t_rcv', by=['track', 'priority'], direction='forward').sort_values('i')
    got = np.where(now['in_force'].to_numpy() == chg['priority'].to_numpy(), chg['t_s'].to_numpy(), later['t_rcv'].to_numpy())
    # the client sends only the newest pending priority of a track (client_ranked.rs), so a change is also taken once the
    # relay has received a later change of the track
    got = pd.Series(np.nan_to_num(got, nan=np.inf)).groupby(chg['track'].to_numpy()).transform(lambda s: s[::-1].cummin()[::-1]).to_numpy()
    lag = np.where(np.isinf(got), np.nan, got - chg['t_s'].to_numpy())
    win, relay = apply_window(run), relay_rtt(run)
    limit = np.array([win(t) + RECEIVE_EXTRA_S + RECEIPT_STAMP_S for t in chg['t_s']])
    if relay is not None:  # the update travels on the viewer's connection, whose RTT grows with the queue of the shaped downlink: the largest RTT from the request to its receipt
        rt, rtt = relay
        for i in np.flatnonzero(lag > limit):
            t = chg['t_s'].to_numpy()[i]
            seen_rtt = rtt[max(np.searchsorted(rt, t, side='right') - 1, 0):np.searchsorted(rt, t + lag[i], side='right')]
            limit[i] = max(run.apply_s, run.apply_s - APPLY_RTT_S + (seen_rtt.max() if len(seen_rtt) else 0.0)) + RECEIVE_EXTRA_S + RECEIPT_STAMP_S
    first = ~chg['track'].duplicated().to_numpy()  # a track's first request is its SUBSCRIBE: the relay reads a burst of them (every viewer's tiles at once) one after another, so it gets the start-up allowance the mismatch share gets
    limit = np.where(first, np.maximum(limit, SETTLE_MAX_S + RECEIPT_STAMP_S - chg['t_s'].to_numpy()), limit)
    judged = chg['t_s'].to_numpy() < req['t_s'].max() - 1.0
    never = judged & np.isnan(lag)
    late = judged & (lag > limit)
    seen = lag[~np.isnan(lag)]
    return {'changes': int(judged.sum()), 'never': int(never.sum()), 'late': int(late.sum()),
            'lag_p50_s': round(float(np.median(seen)), 3) if len(seen) else None, 'lag_p99_s': round(float(np.quantile(seen, 0.99)), 3) if len(seen) else None,
            'lag_max_s': round(float(seen.max()), 3) if len(seen) else None,
            'subscribe_lag_max_s': round(float(np.nanmax(lag[first])), 3) if np.isfinite(lag[first]).any() else None,
            'examples': [(round(float(t), 2), k, int(p)) for t, k, p in chg.loc[never | late, ['t_s', 'track', 'priority']].head(5).itertuples(index=False)]}


def window_allowance(run: Run, n_w):
    """Bytes per WINDOW_S window that may still be in the shaper's queue and on the delayed link from before the window
    (sent under older priorities): queue + rate x (delay + 20 ms), from the trace steps applied in the window and the
    second before it, else the run's cap and NET_DELAY."""
    if not run.rj.get('net_trace'):
        delay = pd.to_numeric(run.rj.get('net_delay', 0), errors='coerce')
        return np.full(n_w, run.queue_bytes(run.mbps) + run.mbps * 1e6 / 8 * ((0.0 if pd.isna(delay) else delay) + 20) / 1e3)
    applied = read_csv(run.vd / 'net_trace_applied.csv')
    if applied is None:
        return None
    t = applied['trace_s'].to_numpy(dtype=float)
    rate = pd.to_numeric(applied['applied_mbps'], errors='coerce').ffill().fillna(run.mbps).to_numpy()
    dl = pd.to_numeric(applied['delay_ms'], errors='coerce').ffill().fillna(0).to_numpy()
    queue_kb = pd.to_numeric(applied['queue_kb'], errors='coerce').ffill().to_numpy() if 'queue_kb' in applied else None  # per client since 2026-11-14
    out = np.empty(n_w)
    for w in range(n_w):
        lo, hi = w * WINDOW_S - 1.0, (w + 1) * WINDOW_S
        k = (t < hi) & (np.append(t[1:], np.inf) > lo)  # steps in force at some point of [lo, hi)
        queue = queue_kb[k].max() * 1e3 if queue_kb is not None and not np.isnan(queue_kb[k]).all() else run.queue_bytes(rate[k].max())
        out[w] = (queue + rate[k].max() * 1e6 / 8 * (dl[k].max() + 20) / 1e3) if k.any() else np.nan  # NaN: no step yet
    return out


def released_bytes(run: Run, n_w):
    """Per WINDOW_S window, bytes the client read beyond what reached its socket in the window (link_log.csv
    stream_read_bytes minus udp_rx_bytes, interpolated at the window edges, at least 0). Those bytes crossed the link
    earlier: data held behind a gap that a retransmission filled (QUIC sends lost data before new data, RFC 9000 §13.3;
    bug 19), or data the client read late (a client stall, which this excuses too). A lower bound: udp_rx_bytes counts
    packet headers. They leave the inversion count altogether instead of being judged in the window they crossed the
    link, so a fault in the same windows is partly hidden (priority_check.json reports the share before and the bytes
    released). Zeros without the log."""
    link = run.link
    if link is None or 'stream_read_bytes' not in link:
        return np.zeros(n_w)
    lt = link['t_s'].to_numpy()
    at = lambda col: np.interp(np.arange(n_w + 1) * WINDOW_S, lt, link[col].to_numpy(dtype=float), left=0.0)
    return np.maximum(np.diff(at('stream_read_bytes')) - np.diff(at('udp_rx_bytes')), 0.0)


def resent_bytes(run: Run, names, n_w):
    """(window x track bytes the relay resent after loss, reason) from the send log's retx; (None, reason) without it.
    QUIC sends lost data before new data whatever the stream's priority (RFC 9000 §13.3, bug 19), so these bytes are no
    inversion. retx is cumulative per stream and a track can have two streams at once (an old one QUIC still lists and
    its new one after a SUBSCRIBE again): per sample the track's sum, of which only rises count (an absent track sums
    to 0, so a new stream counts from 0). A lower bound: a stream gone in the same sample as another one rises hides
    that rise."""
    conn, why, _ = viewer_connection(run)
    t0 = run.client_json.get('t0_epoch_ms')
    if conn is None or t0 is None or not (run.srv / 'send_log.csv').exists():
        return None, why or 'missing: send_log.csv or client.json t0_epoch_ms'
    sl = send_log(run, conn)
    if 'retx' not in sl:
        return None, 'send_log.csv without resent bytes (relay before 2026-11-17)'
    col = {n: i for i, n in enumerate(names)}
    sl = sl.assign(track=sl['track'].str.replace(r'^.*--', '', regex=True), retx=pd.to_numeric(sl['retx'], errors='coerce').fillna(0))
    s = sl[sl['track'].isin(col)].groupby(['ms', 'track'])['retx'].sum().unstack(fill_value=0.0)
    s = s.reindex(pd.Index(np.unique(sl['ms']), name='ms'), fill_value=0.0)  # a sample with rows of other tracks only
    rise = np.maximum(s.diff().fillna(s), 0.0)
    w = (rise.index.to_numpy(dtype=float) - t0) / 1e3 / WINDOW_S
    ok = (w >= 0) & (w < n_w)
    out = np.zeros((n_w, len(names)))
    np.add.at(out, (w[ok].astype(int)[:, None], rise.columns.map(col).to_numpy()[None, :]), rise.to_numpy()[ok])
    return out, ''


def window_inversions(run: Run, req, grid, names, size, cum, inc):
    """Per WINDOW_S window: share of received bytes sent while strictly more urgent tracks still had data to send,
    less the bytes a filled gap released (released_bytes) and, per track, at most its bytes the relay resent in the
    window or the one before (resent_bytes: sent then, received in the window)."""
    step = grid[1] - grid[0]
    n_w = int(run.session_s / WINDOW_S)
    allowance = window_allowance(run, n_w)
    if allowance is None:
        return None
    per = int(round(WINDOW_S / step))
    col = {n: i for i, n in enumerate(names)}
    req = req[req['track'].isin(col)]
    ticks = np.sort(req['t_s'].unique())
    piv = req.pivot_table(index='t_s', columns='track', values='priority', aggfunc='last').reindex(columns=names)
    P = piv.to_numpy(dtype=float)  # tick x track, NaN = not requested / complete
    sub = read_csv(run.vd / 'subscribes.csv')
    if sub is not None:  # a track the buffer evicted is SUBSCRIBEd again: count from its latest SUBSCRIBE, which asks for what the client did not hold then (held_bytes: 0 unless the buffer kept the track's first objects)
        sub = sub.assign(track=sub['track_alias'].map(run.tracks.set_index('track_alias')['name'])).sort_values('t_s', kind='stable')
        subs = [sub.loc[sub['track'] == n, 't_s'].to_numpy() for n in names]
        helds = [sub.loc[sub['track'] == n, 'held_bytes'].to_numpy(dtype=float) if 'held_bytes' in sub else np.zeros(len(x)) for n, x in zip(names, subs)]
        ev = read_csv(run.vd / 'evictions.csv')  # an evicted track is unsubscribed: no longer wanted, so nothing waits for it
        ev = ev.assign(track=ev['track'].map(run.tracks.drop_duplicates('track').set_index('track')['name'])) if ev is not None else None
        evs = [np.sort(ev.loc[ev['track'] == n, 't_s'].to_numpy()) if ev is not None else np.array([]) for n in names]
    else:  # older runs: the first request
        first = req.groupby('track')['t_s'].min().reindex(names).to_numpy()
        subs = [np.array([] if np.isnan(f) else [f]) for f in first]
        helds = [np.zeros(len(x)) for x in subs]
        evs = [np.array([]) for _ in names]
    inv = np.zeros((n_w, len(names)))
    got = np.zeros(n_w)
    for w in range(n_w):
        t0, t1 = w * WINDOW_S, (w + 1) * WINDOW_S
        b = inc[w * per:(w + 1) * per].sum(axis=0)
        got[w] = b.sum()
        if got[w] == 0 or t0 < FIRST_S or np.isnan(allowance[w]):
            continue
        sel = (ticks >= t0 - run.apply_s) & (ticks < t1)
        if not sel.any():
            continue
        W = P[sel]
        best_a = np.nanmin(np.where(np.isnan(W), np.inf, W), axis=0)  # most urgent value of the track in the window (generous to it)
        worst_b = np.nanmax(np.where(np.isnan(W), -np.inf, W), axis=0)  # least urgent value
        j = [np.searchsorted(x, t1, side='right') - 1 if len(x) and x[0] <= t1 else -1 for x in subs]
        last = np.array([x[i] if i >= 0 else np.inf for x, i in zip(subs, j)])
        held = np.array([h[i] if i >= 0 else 0.0 for h, i in zip(helds, j)])
        at_sub = cum[np.clip((np.where(np.isfinite(last), last, 0) / step).astype(int), 0, len(grid) - 1), np.arange(len(names))]
        remaining = np.maximum(size - held - (cum[(w + 1) * per - 1] - at_sub), 0)  # left after the window: a more urgent track that finished inside it was sent first
        evicted = np.array([bool(((e > l) & (e <= t1)).any()) for e, l in zip(evs, last)])
        present = np.isfinite(worst_b) & (remaining > 0) & (last <= t0 - run.apply_s) & ~evicted  # a track SUBSCRIBEd in the last run.apply_s is not yet at the relay
        # a track with strictly more urgent tracks above it: sum their remaining bytes (cumulative over worst_b order)
        order = np.argsort(np.where(present, worst_b, np.inf))
        rem_sorted = np.where(present, remaining, 0)[order]
        csum = np.cumsum(rem_sorted) - rem_sorted
        w_sorted = np.where(present, worst_b, np.inf)[order]
        for j in np.nonzero(b > 0)[0]:
            if not np.isfinite(best_a[j]):
                continue
            k = np.searchsorted(w_sorted, best_a[j] - PRIORITY_MARGIN, side='left')  # tracks whose least urgent value is more urgent than best_a[j]
            above = csum[k - 1] + rem_sorted[k - 1] if k > 0 else 0.0
            if above > allowance[w]:
                inv[w, j] = b[j]
    rel = released_bytes(run, n_w)
    resent, resent_why = resent_bytes(run, names, n_w)
    res = np.zeros(n_w) if resent is None else np.minimum(inv, resent + np.vstack([np.zeros((1, len(names))), resent[:-1]])).sum(axis=1)
    raw = inv.sum(axis=1)
    return np.maximum(raw - rel - res, 0.0), got, allowance, raw, rel, res, resent_why


def touched_complete(grid, size, cum):
    touched = (cum > 0).sum(axis=1)
    complete = (cum >= size - 1).sum(axis=1)
    return touched, complete


def wanted_incomplete(run: Run, grid, names, size, cum):
    """Per grid time: tracks the tile quality model wanted (q̂ > 0 at the latest model tick) that are not complete; None
    without q_hat.csv."""
    q = read_csv(run.vd / 'q_hat.csv')
    if q is None:
        return None
    score = 'q_hat' if 'q_hat' in q else 'vd_score'  # the tile-based model writes its V/d² score in that column
    q = q[q[score] > 0].assign(track=lambda d: 'tile_' + d['tile'].astype(str) + '_0_0_' + d['dir'].astype(str))
    col = {n: i for i, n in enumerate(names)}
    ticks = np.sort(q['t_s'].unique())
    idx = {t: k for k, t in enumerate(ticks)}
    wanted = np.zeros((len(ticks), len(names)), dtype=bool)
    ok = q['track'].isin(col)
    wanted[q.loc[ok, 't_s'].map(idx).to_numpy(), q.loc[ok, 'track'].map(col).to_numpy()] = True
    at = np.clip(np.searchsorted(ticks, grid, side='right') - 1, 0, len(ticks) - 1)
    return (wanted[at] & (cum < size - 1)).sum(axis=1)


def check_urgent_first(run: Run, plot):
    out = {'status': NOT_CHECKED}
    if not run.client_ranked or run.tracks is None or run.arr is None:
        return out | ({'status': NA} if not run.client_ranked else {'reason': 'missing tracks.csv / arrivals.csv'})
    grid, names, size, cum, inc = per_track_progress(run)
    parts = {}
    req, src = run.requests()
    out['requests_from'] = src
    if req is None:
        parts['inversions'] = {'status': NOT_CHECKED, 'reason': 'no requested priorities (priorities.csv missing; q_hat.csv is the request only for rank-type delivery)'}
    else:
        res = window_inversions(run, req, grid, names, size, cum, inc)
    if req is not None and res is None:
        parts['inversions'] = {'status': NOT_CHECKED, 'reason': 'network trace without net_trace_applied.csv: no in-flight allowance'}
    elif req is not None:
        inv, got, allowance, raw, rel, resent, resent_why = res
        w0, total = int(FIRST_S / WINDOW_S), got[int(FIRST_S / WINDOW_S):].sum()
        share = float(inv.sum() / total) if total else None
        parts['inversions'] = {'status': NOT_CHECKED if share is None else (PASS if share <= INVERSION_MAX else FAIL),
                               'share': None if share is None else round(share, 4), 'max': INVERSION_MAX,
                               'share_before_release': round(float(raw.sum() / total), 4) if total else None,
                               'released_share': round(float(rel[w0:].sum() / total), 4) if total else None,
                               'resent_share': round(float(resent[w0:].sum() / total), 4) if total and not resent_why else None,
                               **({'resent_not_counted': resent_why} if resent_why else {}),
                               'allowance_bytes_median': round(float(np.nanmedian(allowance)))}
        plot['inv'] = (np.arange(len(inv)) * WINDOW_S, np.where(got > 0, inv / np.maximum(got, 1), np.nan))
    touched, complete = touched_complete(grid, size, cum)
    plot['tiles'] = (grid, touched, complete)
    scene = size.sum()
    # tiles of one tile model: touched/complete count tracks (canonical-D has one track per direction: the client takes one)
    if run.method != 'moqsplat' and run.delivery in ('share', 'rank', 'whole'):
        recv = cum.sum(axis=1)
        short = (recv < 0.5 * scene) & (grid >= 2.0) & (touched >= 10)
        wanted_open = wanted_incomplete(run, grid, names, size, cum)
        if wanted_open is not None:
            short &= wanted_open >= INTERLEAVE_MIN_OPEN
        if short.sum() < 5:
            parts['interleave'] = {'status': NA, 'reason': f'data is not short for long enough (<5 s with < 50 % of the scene received, >= 10 tiles touched{"" if wanted_open is None else f" and >= {INTERLEAVE_MIN_OPEN} wanted tiles incomplete"})'}
        else:
            ratio = float(np.median(complete[short] / touched[short]))
            parts['interleave'] = {'status': NA, 'median_complete_over_touched': round(ratio, 3), 'delivery': run.delivery,
                                   'seconds_evaluated': round(float(short.sum() * (grid[1] - grid[0])), 1)}
    else:
        parts['interleave'] = {'status': NA, 'reason': 'MoQSplat has layered groups, not tiles' if run.method == 'moqsplat' else f'delivery {run.delivery!r}'}
    out['parts'] = parts
    out['status'] = verdict(list(parts.values()))
    return out


def read_edge_positions(p: Path):
    """{group: count} of Gaussians the edge wrote per tick (edge_positions_<sid>.bin: group u64, count u32, positions u32)."""
    data = p.read_bytes()
    o, res = 0, {}
    while o + 12 <= len(data):
        g, n = struct.unpack_from('<QI', data, o)
        if o + 12 + 4 * n > len(data):
            break
        res[g] = n
        o += 12 + 4 * n
    return res


def path_delay_s(run: Run):
    """The pose's way up and the data's way down: one server-relay plus one relay-client round trip, and the shaper
    queue in front of the client (queue / rate). Trace runs: the means over the session."""
    rtt_ms = float(run.rj.get('server_relay_rtt_ms') or 0)
    applied = read_csv(run.vd / 'net_trace_applied.csv') if run.rj.get('net_trace') else None
    if applied is not None:
        rate = pd.to_numeric(applied['applied_mbps'], errors='coerce').mean()
        rtt_ms += pd.to_numeric(applied['delay_ms'], errors='coerce').fillna(0).mean() if 'delay_ms' in applied else 0
        q_kb = pd.to_numeric(applied['queue_kb'], errors='coerce').mean() if 'queue_kb' in applied else run.queue_kb
    else:
        rate = run.mbps
        rtt_ms += float(run.rj['net_delay']) if str(run.rj.get('net_delay', '')).replace('.', '', 1).isdigit() else 0
        q_kb = run.queue_kb
    queue_s = q_kb * 8e3 / (rate * 1e6) if rate and rate > 0 and q_kb else 0.0
    return rtt_ms / 1e3 + queue_s


@functools.cache
def viewer_conn_log(run: Run):
    """Trace runs: ((applied trace, the relay's conn_log rows of this viewer's connection with t = trace time s), '') or
    (None, why not); (None, '') with fixed caps."""
    if not run.rj.get('net_trace'):
        return None, ''
    applied = read_csv(run.vd / 'net_trace_applied.csv')
    if applied is None:
        return None, 'no net_trace_applied.csv'
    conn, why, peer = viewer_connection(run)
    if conn is None:
        return None, why
    if not (run.srv / 'conn_log.csv').exists():
        return None, 'no server/conn_log.csv'
    c = pd.read_csv(run.srv / 'conn_log.csv', usecols=['epoch_ms', 'connection', 'peer', 'bandwidth_estimate_bps', 'cwnd_bytes', 'rtt_ms', 'lost_packets'])
    c = c[(c['connection'] == conn) & (c['peer'] == peer)].sort_values('epoch_ms')
    if c.empty:
        return None, f'no conn_log row of connection {conn} ({peer})'
    return (applied, c.assign(t=c['epoch_ms'] / 1e3 - applied['wall_s'].iloc[0] + applied['trace_s'].iloc[0])), ''


def recent_drops(run: Run, grid):
    """Per grid time, packets the viewer's shaper (queue overflow, tbf, and random loss, netem) dropped in the DROP_RECENT_S
    before it; zeros without tc_stats.log (then no window cap applies)."""
    tcs = [tc_counters(run, kind) for kind in ('tbf', 'netem')]
    cum = [np.interp(grid, tc[0], tc[2]) for tc in tcs if tc is not None]
    return sum(c - np.interp(grid - DROP_RECENT_S, tc[0], tc[2]) for c, tc in zip(cum, [t for t in tcs if t is not None])) if cum else np.zeros(len(grid))


@functools.cache  # once per run: the rate check asks for many intervals
def link_allowed(run: Run):
    """Trace runs: (times s, payload bytes/s) the link and QUIC allowed toward this viewer on a 50 ms grid: the slowest of
    the applied trace rate, the relay's BBR bandwidth estimate of the viewer's connection and its congestion window per
    RTT (cwnd / smoothed RTT: BBR cuts the window after a loss episode, Campus peer-to-peer replay8 viewer 85 at 7-9 s), the last only within DROP_RECENT_S of the shaper's own drops (DROP_MIN_PKTS): a relay or server fault that inflates the RTT must not excuse itself,
    x payload share. What QUIC's standard congestion control does with a trace (ramp after a rise, 10 s min-RTT window,
    loss response) is expected, not a fault (user 2026-11-16). None without a trace or the logs. Trace time = the client's clock, as everywhere here."""
    log, _ = viewer_conn_log(run)
    if log is None:
        return None
    applied, c = log
    grid = np.arange(0, run.session_s + 60, 0.05)
    ts = applied['trace_s'].to_numpy(dtype=float)
    trace = pd.to_numeric(applied['applied_mbps'], errors='coerce').ffill().fillna(0).to_numpy() * 1e6 / 8
    ct = c['t'].to_numpy()
    at = lambda t, v: v[np.clip(np.searchsorted(t, grid, side='right') - 1, 0, None)]
    window = at(ct, c['cwnd_bytes'].to_numpy(dtype=float) / (c['rtt_ms'].to_numpy(dtype=float) / 1e3))
    drops = recent_drops(run, grid)
    window = np.where(drops >= DROP_MIN_PKTS, window, np.inf)  # without the shaper's own drops a short window is the connection's, not a response to them
    return grid, np.minimum.reduce([at(ts, trace), at(ct, c['bandwidth_estimate_bps'].to_numpy(dtype=float) / 8), window]) * float(run.rj.get('payload_share', 1.0))


def trace_link_missing(run: Run):
    """Trace runs: why link_allowed has no answer, which the rate and fresh_order checks need (then not checked, never
    judged against the cap); '' when it has one or the run has fixed caps."""
    return viewer_conn_log(run)[1]


def allowed_mb(run: Run, cr, t0, t1):
    """MB of payload allowed from t0 to t1: link_allowed on trace runs, else check_run.py's (the cap)."""
    la = link_allowed(run)
    if la is None:
        return cr.allowed_mb(run.rj, run.vd, t0, t1)
    grid, rate = la
    m = (grid >= t0) & (grid < t1)
    return float(rate[m].sum() * 0.05 / 1e6)


def drain_allowance(run: Run, ticks, send_margin, tick_s):
    """Trace runs: per group, the time beyond send_margin ticks a first-in-first-out queue needed to carry it: fed with
    what the server sent (edge_ticks bytes at the group's pose time) and drained at what the link and QUIC allowed
    (link_allowed). After a rate drop the data sent at the old rate drains at the new one (expected, user 2026-11-16).
    A group whose last datagrams were declared lost after it drained also waits for their retransmission, by up to
    LOSS_TIME_THRESHOLD x RTT (RFC 9002 §6.1.2); a loss declared while the group still drains is sent again ahead of its
    remaining data (older groups have higher priority, quinn sends a stream's retransmissions first), so it costs
    nothing. The client's arrivals are not an input, so a delivery stall is not excused. Returns (allowance, loss wait)
    per group; ({}, {}) on fixed caps."""
    la = link_allowed(run)
    if la is None:
        return {}, {}
    grid, rate = la
    cap = np.concatenate([[0.0], np.cumsum(rate[:-1] * 0.05)])  # payload bytes allowed by each grid time
    g = ticks.sort_values('group')
    pose = g['pose_t'].to_numpy(dtype=float)
    sent_by = np.cumsum(g['bytes'].to_numpy(dtype=float))
    fed = np.concatenate([[0.0], sent_by])[np.searchsorted(pose, grid, side='right')]  # bytes sent by each grid time
    fed_before = np.concatenate([[0.0], fed[:-1]])
    out = cap + np.minimum.accumulate(fed_before - cap)  # queue output (Reich's formula), never above what was fed
    done = np.maximum(grid[np.minimum(np.searchsorted(np.minimum(out, fed), sent_by, side='left'), len(grid) - 1)],
                      pose + send_margin * tick_s)
    (_, c), _ = viewer_conn_log(run)
    ct, lost, rtt = c['t'].to_numpy(), c['lost_packets'].to_numpy(dtype=float), c['rtt_ms'].to_numpy(dtype=float) / 1e3
    i1 = np.maximum(np.searchsorted(ct, done, side='right') - 1, 0)
    i2 = np.maximum(np.searchsorted(ct, done + LOSS_TIME_THRESHOLD * rtt[i1], side='right') - 1, 0)
    wait = np.where(lost[i2] > lost[i1], LOSS_TIME_THRESHOLD * rtt[i1], 0.0)
    return dict(zip(g['group'], done - pose - send_margin * tick_s + wait)), dict(zip(g['group'], wait))


def tc_counters(run: Run, kind: str):
    """(times s, bytes sent, packets dropped) of the viewer's shaper qdisc `kind` from tc_stats.log (one sample a second,
    trace time; edge/tc_stats.py reads both shaper layouts). None without the log or two samples."""
    log, t0, (port, _) = run.path / 'tc_stats.log', run.client_json.get('t0_epoch_ms'), viewer_port(run)
    if not log.exists() or t0 is None or port is None:
        return None
    rows = log_counters(log.read_text(), kind, int(port))
    return (np.array([r[0] - t0 / 1e3 for r in rows]), np.array([float(r[1]) for r in rows]), np.array([float(r[2]) for r in rows])) if len(rows) >= 2 else None


def link_busy(run: Run):
    """Trace runs: (times s, seconds the viewer's link was full by each time), from the shaper's counters (tc_stats.log,
    one sample a second): an interval counts when the viewer's shaper (tbf) sent at least BUSY_MIN of what the applied
    trace allowed in it. A full link after a rate drop carries retransmissions and data behind loss gaps, which the drain
    model does not count (bug 29); a stall of the relay or the server idles the link. A client that stops reading does not
    idle it (its socket buffer takes the data, then the kernel drops it: udp_stats.log). None without the logs."""
    applied, t0 = read_csv(run.vd / 'net_trace_applied.csv'), run.client_json.get('t0_epoch_ms')
    tc = tc_counters(run, 'tbf')
    if applied is None or tc is None:
        return None
    ts, sent, _ = tc
    steps = (applied['wall_s'] + pd.to_numeric(applied['call_ms'], errors='coerce') / 1e3 - t0 / 1e3).to_numpy()
    rate = pd.to_numeric(applied['applied_mbps'], errors='coerce').ffill().fillna(0).to_numpy() * 1e6 / 8  # a refused step: the old rate
    grid = np.arange(ts[0], ts[-1] + 0.01, 0.01)
    cap = np.concatenate([[0.0], np.cumsum(rate[np.clip(np.searchsorted(steps, grid[:-1], side='right') - 1, 0, None)] * 0.01)])
    full = np.diff(sent) >= BUSY_MIN * np.diff(np.interp(ts, grid, cap))
    return ts, np.concatenate([[0.0], np.cumsum(np.diff(ts) * full)])


def check_fresh_order(run: Run, plot):
    out = {'status': NA}
    if not run.server_ranked:
        return out
    ed = run.srv / 'edge'
    ticks = read_csv(ed / f'edge_ticks_{run.sid}.csv')
    if ticks is None or run.arr is None:
        return out | {'status': NOT_CHECKED, 'reason': 'missing edge_ticks / arrivals.csv'}
    if 'tick_s' not in run.rj or 'send_margin' not in run.rj:
        return out | {'status': NOT_CHECKED, 'reason': 'run.json has no tick_s / send_margin'}
    if why := trace_link_missing(run):
        return out | {'status': NOT_CHECKED, 'reason': f'no drain allowance: {why}'}
    tick_s = float(run.rj['tick_s'])
    ar = run.arr[run.arr['t_s'] <= run.session_s]
    pose_t = dict(zip(ticks['group'], ticks['pose_t']))  # client clock (frame / fps), the arrivals clock to within start-up
    ar = ar[ar['group'].isin(pose_t)]
    lag = ar['t_s'].to_numpy() - ar['group'].map(pose_t).to_numpy()
    allowance, loss_wait = drain_allowance(run, ticks, float(run.rj['send_margin']), tick_s)
    drain = ar['group'].map(allowance).fillna(0.0).to_numpy()
    busy = link_busy(run) if allowance else None
    if busy is not None:  # after the drain allowance, the seconds the link was full held the group, not the system
        done = ar['group'].map(pose_t).to_numpy() + float(run.rj['send_margin']) * tick_s + drain
        t_arr = ar['t_s'].to_numpy()
        full = np.where(t_arr > done, np.interp(t_arr, *busy) - np.interp(done, *busy), 0.0)
    else:
        full = np.zeros(len(ar))
    cnt = ar['count'].to_numpy()

    def pct(x, q):  # weighted by Gaussians
        o = np.argsort(x)
        c = np.cumsum(cnt[o])
        return round(float(x[o][np.searchsorted(c, q * c[-1])]), 3) if len(c) else None

    p90 = pct(lag - drain - full, 0.9)
    limit = (float(run.rj['send_margin']) + FRESH_EXTRA_TICKS) * tick_s + path_delay_s(run)
    out.update(p90_s=p90, p50_s=pct(lag - drain - full, 0.5), limit_s=round(limit, 3), tick_s=tick_s,
               p90_s_before_full_link=pct(lag - drain, 0.9), full_link='not checked: no tc_stats.log' if busy is None and allowance else
               round(float((cnt * (full > 0)).sum() / cnt.sum()), 3) if len(cnt) else None)
    if drain.any():
        w = np.array(list(loss_wait.values()))
        out.update(p90_s_before_drain=pct(lag, 0.9), drain_allowance_max_s=round(float(drain.max()), 3),
                   loss_wait_share=round(float((w > 0).mean()), 3), loss_wait_median_s=round(float(np.median(w[w > 0])), 3) if (w > 0).any() else 0.0)
    pos_file = ed / f'edge_positions_{run.sid}.bin'
    if pos_file.exists():
        written = read_edge_positions(pos_file)
        got = ar.groupby('group')['count'].sum()
        done = [g for g in written if ticks['group'].isin([g]).any() and pose_t[g] <= run.session_s - 3]
        w = sum(written[g] for g in done)
        out['written_gaussians_arrived'] = round(float(sum(min(got.get(g, 0), written[g]) for g in done) / w), 4) if w else None
    else:
        out['written_gaussians_arrived'] = 'not checked: no edge_positions file'
    out['status'] = NOT_CHECKED if p90 is None else (PASS if p90 <= limit else FAIL)
    plot['lag'] = (ar['t_s'].to_numpy(), lag)
    return out


def allowed_while_requested(run: Run, cr, t0, t1):
    """Client-ranked: MB the link allowed from t0 to t1 counting only the time when the client had requested data not yet
    received: per SUBSCRIBE its track's size, less what the client held of it then (subscribes.csv held_bytes: the first
    objects the buffer kept; 0 or no such column = the whole track), minus the kept arrivals of that track, until the
    client buffer evicts (unsubscribes) the track (evictions.csv). A client that holds
    every track it asked for, or a full buffer that admits nothing, leaves the link idle by its own choice (LTS-like asks
    only for tiles in view), not by a testbed fault. With buffer policy none (no eviction), an arrival the full buffer
    drops (kept 0) ends its track's request like an eviction: the client keeps none of the rest. None when not
    client-ranked or the logs are missing."""
    sub = read_csv(run.vd / 'subscribes.csv') if run.client_ranked and run.vd else None
    if sub is None or run.tracks is None or run.arr is None:
        return None
    size = run.tracks.set_index('track_alias')['size_bytes']
    if not sub['track_alias'].isin(size.index).all():
        return None
    arr = run.arr[run.arr['kept'] > 0] if 'kept' in run.arr else run.arr
    no_room = run.arr[run.arr['kept'] == 0] if 'kept' in run.arr and run.client_json.get('buffer_policy') == 'none' else run.arr[:0]
    ev = read_csv(run.vd / 'evictions.csv')
    alias = run.tracks.drop_duplicates('track').set_index('track')['track_alias']  # evictions.csv names the client's track index
    rows = sorted([(t, 0, a, h) for t, a, h in zip(sub['t_s'], sub['track_alias'], sub['held_bytes'] if 'held_bytes' in sub else [0] * len(sub))]
                  + [(t, 1, a, b) for t, a, b in zip(arr['t_s'], arr['track_alias'], arr['bytes'])]
                  + ([(t, 2, alias[k]) for t, k in zip(ev['t_s'], ev['track']) if k in alias.index] if ev is not None else [])
                  + [(t, 2, a) for t, a in zip(no_room['t_s'], no_room['track_alias'])],
                  key=lambda r: (r[0], r[1]))  # at one time: SUBSCRIBE, then arrivals, then eviction
    left, total, open_ = {}, 0.0, []
    for r in rows:
        a, kind = r[2], r[1]
        if kind == 0:  # SUBSCRIBE: what the client does not hold of the track
            total += size[a] - r[3] - left.get(a, 0.0)
            left[a] = float(size[a] - r[3])
        else:  # an arrival takes its bytes, an eviction the rest of the track
            d = min(r[3], left.get(a, 0.0)) if kind == 1 else left.get(a, 0.0)
            left[a] = left.get(a, 0.0) - d
            total -= d
        open_.append(total > 1e-6)
    t = [r[0] for r in rows]
    mb = 0.0
    for i in np.flatnonzero(open_):
        a, b = max(t[i], t0), min(t[i + 1] if i + 1 < len(t) else t1, t1)
        if b > a:
            mb += allowed_mb(run, cr, a, b)
    return mb


def allowed_while_offered(run: Run, cr, t0, t1):
    """Server-ranked: MB the link allowed from t0 to t1, where in the tick after each selector tick (pose time t_client,
    tick_s long) at most what the server had sent and the viewer had not yet received (bytes_sent - bytes_rx in the
    selector's tick log). A selector with everything in view sent leaves the link idle by the method's choice, not by a
    testbed fault. Time no tick covers counts the whole allowance: a server, relay or client that stops the ticks (no
    pose, no tick) is not excused, and a delivery stall keeps bytes_rx back. None when not server-ranked or without the
    log or tick_s."""
    ticks = read_csv(run.srv / 'edge' / 'selector' / f'ticks_{run.sid}.csv') if run.server_ranked else None
    if ticks is None or 'tick_s' not in run.rj:
        return None
    tick_s = float(run.rj['tick_s'])
    t = ticks['t_client'].to_numpy(dtype=float)
    offered = np.maximum(ticks['bytes_sent'].to_numpy(dtype=float) - ticks['bytes_rx'].to_numpy(dtype=float), 0.0) / 1e6
    first = min(t[0], t1) if len(t) else t1
    mb = allowed_mb(run, cr, t0, first) if first > t0 else 0.0  # before the first tick
    for a, b, o in zip(t, np.append(t[1:], t1), offered):
        a, b = max(a, t0), min(b, t1)
        if b > a:
            mid = min(b, a + tick_s)
            mb += min(allowed_mb(run, cr, a, mid), o) + (allowed_mb(run, cr, mid, b) if b > mid else 0.0)
    return mb


def check_rate(run: Run, cr, plot):
    out = {'status': NOT_CHECKED, 'link': run.link_label()}
    if run.arr is None or not run.rj:
        return out | {'reason': 'missing run.json / arrivals.csv'}
    if why := trace_link_missing(run):
        return out | {'reason': f'no link allowance: {why}'}
    row = cr.check(run.path, run.vd)
    ar = run.arr[run.arr['t_s'] <= run.session_s]
    before = ar[ar['t_s'] < STEADY_FROM_S]['bytes'].sum() / 1e6
    after = ar[ar['t_s'] >= STEADY_FROM_S]['bytes'].sum() / 1e6
    scene_left = float(row['scene_mb']) - before if row.get('scene_mb') not in ('', None) else float('inf')
    allowed = allowed_mb(run, cr, STEADY_FROM_S, run.session_s)
    requested = allowed_while_requested(run, cr, STEADY_FROM_S, run.session_s)
    offered = allowed_while_offered(run, cr, STEADY_FROM_S, run.session_s)
    if requested is not None:
        out['allowed_while_data_requested_mb'] = round(requested, 1)
        allowed = requested
    elif offered is not None:
        out['allowed_while_data_offered_mb'] = round(offered, 1)
        allowed = offered
    frac = after / min(allowed, scene_left) if min(allowed, scene_left) > 0 else None
    out.update(received_mb=row.get('mb'), frac_of_allowed_whole_window=row.get('frac_window'), frac_of_allowed_steady=None if frac is None else round(frac, 4),
               steady_from_s=STEADY_FROM_S, min=RATE_MIN)
    if requested == 0:  # the client asked for nothing after the start (e.g. its no-eviction buffer full by then): nothing to judge
        out['reason'] = f'no data requested after {STEADY_FROM_S} s'
    parts = [{'status': NA if requested == 0 else NOT_CHECKED if frac is None else (PASS if frac >= RATE_MIN else FAIL)}]
    if run.rj.get('net_trace'):
        applied = read_csv(run.vd / 'net_trace_applied.csv')
        if applied is None:
            parts.append({'status': NOT_CHECKED})
            out['steps'] = 'not checked: no net_trace_applied.csv'
        else:
            steps = follow_steps(run, applied, plot)
            out['steps'] = steps
            if steps:
                parts.append({'status': verdict([{'status': s['status']} for s in steps])})
            else:  # the allowance share alone decides
                out['steps'] = 'n/a: every step shorter than 1.5 s'
    out['status'] = verdict(parts)
    t = run.arr['t_s'].to_numpy()
    b = run.arr['bytes'].to_numpy(dtype=float)
    bins = np.arange(0, run.session_s + 0.5, 0.5)
    plot['rate'] = (bins[:-1], np.histogram(t, bins, weights=b)[0] * 8 / 1e6 / 0.5)
    return out


def follow_steps(run: Run, applied, plot):
    """The receive rate follows each rate step of the trace: from 0.5 s after a step to 1.5 s, within STEP_TOLERANCE of the
    applied rate x payload share (a high rate needs data left to send: not checked once the scene is complete). Only steps
    lasting at least 1.5 s are tested (a full 1 s window); runs on traces with shorter steps (5G, 1 s) are judged by the
    share of the allowance received (frac_of_allowed_steady) and edge/check_limits.py."""
    share = float(run.rj.get('payload_share', run.rj.get('relay_pace', 0.95)))
    a = applied.copy()
    a['applied_mbps'] = pd.to_numeric(a['applied_mbps'], errors='coerce').ffill()
    t, r = a['trace_s'].to_numpy(dtype=float), a['applied_mbps'].to_numpy(dtype=float)
    ar = run.arr
    res = []
    for i in range(1, len(t)):
        if r[i] == r[i - 1]:
            continue
        end = t[i + 1] if i + 1 < len(t) else run.session_s
        if end - t[i] < 1.5:
            continue
        lo, hi = t[i] + 0.5, t[i] + 1.5
        mb = ar[(ar['t_s'] >= lo) & (ar['t_s'] < hi)]['bytes'].sum() * 8 / 1e6 / (hi - lo)
        want = r[i] * share
        ok = abs(mb - want) <= STEP_TOLERANCE * want if r[i] < r[i - 1] else mb >= (1 - STEP_TOLERANCE) * want
        res.append({'step_s': float(t[i]), 'to_mbps': float(r[i]), 'receive_mbps': round(float(mb), 1), 'expected_mbps': round(float(want), 1),
                    'status': PASS if ok else FAIL})
    return res


def draw(run: Run, result, plot, out_png: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    panels = [k for k in ('tiles', 'inv', 'lag', 'rate') if k in plot]
    if not panels:
        return
    fig, axs = plt.subplots(len(panels), 1, figsize=(8, 2.6 * len(panels)), squeeze=False)
    for ax, k in zip(axs[:, 0], panels):
        if k == 'tiles':
            g, tc, cc = plot['tiles']
            ax.plot(g, tc, label='tiles with data'); ax.plot(g, cc, label='tiles complete')
            ax.set_ylabel('tracks (tiles)'); ax.legend(loc='upper left')
        elif k == 'inv':
            ax.plot(*plot['inv']); ax.axhline(INVERSION_MAX, ls=':', c='gray')
            ax.set_ylabel('share of bytes sent\nbehind more urgent data')
        elif k == 'lag':
            ax.plot(*plot['lag'], '.', ms=1); ax.axhline(result['checks']['fresh_order']['limit_s'], ls=':', c='gray')
            ax.set_ylabel('arrival - pose behind\nthe ranking (s)')
        elif k == 'rate':
            ax.plot(*plot['rate']); ax.set_ylabel('receive rate (Mbit/s)')
        ax.set_xlabel('session time (s)')
    st = {k: v['status'] for k, v in result['checks'].items()}
    fig.suptitle(f"{run.rj.get('scene', '')} {run.method} {run.rj.get('mbps', '')} Mbit/s {run.delivery}: " + ', '.join(f'{k} {v}' for k, v in st.items()), fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def check_trace(run: Run):
    """Every trace step in force within TRACE_LATE_S of its trace time (module doc, trace)."""
    if not run.rj.get('net_trace'):
        return {'status': NA}
    applied = read_csv(run.vd / 'net_trace_applied.csv')
    if applied is None:
        return {'status': NOT_CHECKED, 'reason': 'no net_trace_applied.csv'}
    applied = applied[applied['trace_s'] - applied['trace_s'].iloc[0] <= run.session_s]  # steps after the session do not matter
    done = applied['wall_s'] + pd.to_numeric(applied['call_ms'], errors='coerce') / 1e3
    late = done - applied['wall_s'].iloc[0] - (applied['trace_s'] - applied['trace_s'].iloc[0])
    late[applied['applied_mbps'].astype(str) == 'failed'] = np.inf  # the shaper refused every try: the old rate stayed
    k = int(late.to_numpy().argmax())
    return {'status': PASS if late.iloc[k] <= TRACE_LATE_S else FAIL, 'late_max_s': round(float(late.iloc[k]), 3),
            'at_trace_s': float(applied['trace_s'].iloc[k]), 'limit_s': TRACE_LATE_S}


def check_unsubscribed(run: Run):
    """Client buffer runs: data of an evicted (unsubscribed) track must stop arriving within UNSUB_S of the eviction."""
    if not run.client_ranked:
        return {'status': NA}
    ev = read_csv(run.vd / 'evictions.csv')  # t_s, track (catalog index), gaussians, objects
    if ev is None:
        return {'status': NA, 'reason': 'no client buffer'}
    sub, tr = read_csv(run.vd / 'subscribes.csv'), read_csv(run.vd / 'tracks.csv')
    if sub is None or tr is None or run.arr is None:
        return {'status': NOT_CHECKED, 'reason': 'missing subscribes.csv, tracks.csv or arrivals.csv'}
    if ev.empty:
        return {'status': NA, 'reason': 'no eviction'}
    alias, name = dict(zip(tr['track'], tr['track_alias'])), dict(zip(tr['track'], tr['name']))
    late = 0
    for e in ev.itertuples():
        again = sub[(sub['track'] == name[e.track]) & (sub['t_s'] > e.t_s)]['t_s'].min()  # NaN: never subscribed again
        a = run.arr[(run.arr['track_alias'] == alias[e.track]) & (run.arr['t_s'] > e.t_s + UNSUB_S)]
        late += a[~(a['t_s'] >= again)]['bytes'].sum()
    since = run.arr[run.arr['t_s'] > ev['t_s'].min()]['bytes'].sum()
    share = float(late / since) if since else 0.0
    return {'status': PASS if share <= UNSUB_LATE_MAX else FAIL, 'evictions': len(ev), 'late_mb': round(late / 1e6, 3),
            'late_share_of_data_since_first_eviction': round(share, 4), 'limit': UNSUB_LATE_MAX}


def check_buffer_server(run: Run):
    """Server-ranked client buffer runs, every viewer of the run: kept rows respect the eviction horizon, held rows respect the limit."""
    if not run.server_ranked:
        return {'status': NA}
    if 'buffer_enabled' not in run.rj:
        return {'status': NOT_CHECKED, 'reason': 'run.json has no buffer_enabled'}
    if not run.rj['buffer_enabled']:
        return {'status': NA, 'reason': 'no client buffer'}
    vds = viewer_dirs(run.path)
    missing = [v.name for v in vds if not (v / 'evictions.csv').exists()]
    if not vds or missing:
        return {'status': NOT_CHECKED, 'reason': f'buffer run, no evictions.csv from {missing or "any viewer"}'}
    if 'client_horizon_s' not in run.rj:
        return {'status': NOT_CHECKED, 'reason': 'run.json has no client_horizon_s'}
    from arrival_log import kept_rows
    if 'catalog' not in run.rj:
        return {'status': NOT_CHECKED, 'reason': 'run.json has no catalog'}
    horizon = float(run.rj['client_horizon_s'])
    off = np.asarray(json.load(open(run.rj['catalog']))['index_offsets'])
    inside, worst, beyond, evictions, got, kept = 0, 0.0, 0.0, 0, 0.0, 0.0
    for vd in vds:
        ev, buf, arr = read_csv(vd / 'evictions.csv'), read_csv(vd / 'buffer.csv'), read_csv(vd / 'arrivals.csv')
        if buf is None or arr is None or not (vd / 'arrivals.bin').exists() or not (vd / 'dropped.bin').exists():
            return {'status': NOT_CHECKED, 'reason': f'{vd.name}: missing buffer.csv, arrivals.csv, arrivals.bin or dropped.bin'}
        if ev is None:
            ev = pd.DataFrame({'t_s': [], 'track': []})
        t, pos = kept_rows(vd)
        tile = np.searchsorted(off, pos, side='right') - 1
        for k, e in ev.groupby('track'):
            tt = t[tile == k]
            for te in e['t_s']:
                inside += int(((tt > te) & (tt < te + horizon)).sum())
        n = float(arr['count'].sum())
        # what arrived since the previous tick may pass the limit (a burst after a loss can bring more than one tick of
        # link data); anything beyond it, or a held count over the limit after eviction, means eviction failed
        a = arr.sort_values('t_s')
        kept_by = np.concatenate([[0.0], np.cumsum(a['kept'].to_numpy(dtype=float))])[np.searchsorted(a['t_s'].to_numpy(), buf['t_s'].to_numpy(), side='right')]
        came = np.diff(kept_by, prepend=0.0)
        beyond = max(beyond, float((buf['over_limit_gaussians'].to_numpy() - came).max()),
                     float((buf['held_gaussians'] - buf['limit_gaussians']).max()))
        worst = max(worst, float(buf['over_limit_gaussians'].max()))
        evictions += len(ev)
        got += n
        kept += float(arr['kept'].sum())
    ok = inside == 0 and beyond <= 0
    return {'status': PASS if ok else FAIL, 'viewers': len(vds), 'evictions': evictions, 'kept_inside_horizon': inside, 'horizon_s': horizon,
            'max_over_limit_gaussians': worst, 'max_beyond_last_tick_arrivals_gaussians': round(beyond),
            'dropped_share_of_rows_received': round(1 - kept / got, 4)}


def relay_stuck_ms_max(run: Run):
    """Longest a relay worker stayed in one poll (relay_viewers.log freeze lines, one per second: moqtail::log Freezes
    worker_stuck) during the first viewer's session, None without the log. Reported, not judged. It sees a blocking call
    on a runtime thread, not a task waiting for a lock or for a core."""
    log, t0 = run.srv / 'relay_viewers.log', run.client_json.get('t0_epoch_ms')
    if not log.exists() or t0 is None:
        return None
    stuck = []
    with open(log, errors='replace') as f:
        for line in f:
            if 'worker_stuck_ms_max=' in line:
                m = re.search(r'(\d{4}-\d\d-\d\dT[\d:.]+)Z.*worker_stuck_ms_max=([\d.]+)', re.sub(r'\x1b\[[\d;]*m', '', line))
                if m and 0 <= pd.Timestamp(m[1]).value / 1e6 - t0 <= run.session_s * 1e3:
                    stuck.append(float(m[2]))
    return max(stuck, default=None)


PER_VIEWER_CHECKS = ('applied', 'urgent_first', 'fresh_order', 'rate', 'trace', 'unsubscribed')
ALL_CHECKS = PER_VIEWER_CHECKS + ('buffer',)


def check_viewer(run: Run, cr):
    plot = {}
    checks = {'applied': check_applied(run) if run.client_ranked else {'status': NA}}
    checks['urgent_first'] = check_urgent_first(run, plot)
    checks['fresh_order'] = check_fresh_order(run, plot)
    checks['rate'] = check_rate(run, cr, plot)
    checks['trace'] = check_trace(run)
    checks['unsubscribed'] = check_unsubscribed(run)
    return checks, plot


def check_viewer_dir(path: Path, vd: Path, many: bool, cr=None):
    """One viewer of a run: its checks, its plot written. A pool worker of check_run imports cr itself (a module does not pickle)."""
    if cr is None:
        import check_run as cr
    vrun = Run(path, vd)
    checks, plot = check_viewer(vrun, cr)
    draw(vrun, {'checks': checks}, plot, path / f"priority_check{'_' + vd.name if many else ''}.png")
    return vd.name, checks


def check_run(path: Path, cr, jobs=1):
    """jobs > 1: the run's viewers in that many processes (config experiment.check_jobs: only where nothing streams beside the check)."""
    run = Run(path)
    res = {'run': str(path), 'scene': run.rj.get('scene'), 'method': run.method, 'delivery': run.delivery, 'mbps': run.mbps,
           'link': run.link_label(), 'checks': {}}
    if not run.rj or run.vd is None or not run.method:
        res['checks'] = {k: {'status': NOT_CHECKED, 'reason': 'no run.json, method or viewer folder'} for k in ALL_CHECKS}
    else:
        vds = viewer_dirs(path)
        if jobs > 1 and len(vds) > 1:
            with multiprocessing.Pool(min(jobs, len(vds))) as pool:
                per = dict(pool.starmap(check_viewer_dir, [(path, vd, True) for vd in vds]))
        else:
            per = dict(check_viewer_dir(path, vd, len(vds) > 1, cr) for vd in vds)
        res['viewers'] = per
        for k in PER_VIEWER_CHECKS:  # a run passes a check only if every viewer passes it; details of the first viewer that has the run's verdict
            status = verdict([{'status': v[k]['status']} for v in per.values()])
            shown = next(v[k] for v in per.values() if v[k]['status'] == status)
            res['checks'][k] = shown | {'status': status, 'per_viewer': {n: v[k]['status'] for n, v in per.items()}}
        res['checks']['buffer'] = check_buffer_server(run)  # loops over every viewer itself
        res['relay_stuck_ms_max'] = relay_stuck_ms_max(Run(path, vds[0]))
    res['failed'] = [k for k, v in res['checks'].items() if v['status'] == FAIL]
    res['not_checked'] = [k for k, v in res['checks'].items() if v['status'] == NOT_CHECKED]
    json.dump(res, open(path / 'priority_check.json', 'w'), indent=1, default=str)
    return res


if __name__ == '__main__':
    import check_run as cr  # edge/check_run.py: data received against what the link allowed
    failed = not_checked = False
    args = sys.argv[1:]
    jobs = int(args.pop(args.index('--jobs') + 1)) if '--jobs' in args else 1
    for a in (a for a in args if a != '--jobs'):
        r = check_run(Path(a), cr, jobs)
        failed |= bool(r['failed'])
        not_checked |= bool(r['not_checked'])
        print(a, ' '.join(f"{k}={v['status']}" for k, v in r['checks'].items()), f"relay_stuck_ms_max={r.get('relay_stuck_ms_max')}")
    sys.exit(1 if failed else 2 if not_checked else 0)
