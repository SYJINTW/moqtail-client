"""Streaming runs of one scene and one method on one server: the server starts once, then plays every (cap, run) in turn.
A run is one viewer (single client, single server; folder path<p>) or, with --viewers V, V viewers at once (multiple
clients; folder replay<p>): viewer i of run p plays camera path V p + i and network trace V p + i (mod the counts).

  python3 edge/run_round.py <runs dir> <scene> <method> --caps 50 100 200 --paths 10 [--viewers V] [--first-path p] [--slot k]
      [--gpu g ...] [--bin <pinned bin>] [--config <experiment config.yaml>] [--set key.sub=<json> ...] [--trace-set spline30_90s]
      [--net-trace <trace.csv> ...]
  -> <runs dir>/<scene>/{<cap>mbps|net_trace}/<method>/{path|replay}<p>/{run.json, config.yaml, viewer_<u>/, server -> ../../../server_<method>_<time>, DONE}
     <runs dir>/<scene>/server_<method>_<time>/: logs of the relay and publisher, or Gaussian selector and sender
Viewer id u = 100 x (index of the cap in --caps) + V p + i: the sender keeps its logs per viewer id, so every run
of a server has its own. Viewer i connects on port 4490 + 100 slot + i, capped by shaper/gsmoqt-shape (or replaying a
network trace, shaper/net_trace_replay.py).

Processes (README.md "The methods"): server-ranked: sender (reads the dataset from disk) + Gaussian selector -> relay ->
viewer; client-ranked: publisher -> relay (the publisher PUBLISHes every track, so the relay's cache is full before a viewer joins) -> viewer. The relay's own port carries the
server's connections and is never rate-capped. Settings come from --config with the --set overrides applied (edge/run_experiment.py
passes a variant's); <run>/config.yaml is that effective config, run.json lists the overrides.
A run with DONE is skipped; a run folder without DONE (an earlier failed run) is deleted and streamed again.
"""
import argparse
import contextlib
import fcntl
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from methods import CLIENT_RANKED, DATA, METHODS, dataset, selector_role  # noqa: E402

G = DATA.parent
SHAPE = ['flock', '/tmp/gsmoqt-shape.lock', 'sudo', '-n', '/usr/local/sbin/gsmoqt-shape']
SESSION_END_S = 5  # between runs: the sender ends a viewer's session 3 s after its last pose
# The data disk is one hard drive: a server reading its whole scene at full speed stalls every process that writes to it,
# long enough for the servers already streaming to drop their relay connections. A start-up first reads every file its
# server reads whole (dataset, the selector's source scene) into the page cache at this rate (bytes that come from the
# disk; cached bytes are not limited), one start-up at a time on the machine (PREFETCH_LOCK), so the rate is the disk's.
PREFETCH_MB_S = 60
PREFETCH_LOCK = Path(f'/tmp/gsmoqt_prefetch_{os.getuid()}.lock')  # per user: a file of another user's in sticky /tmp cannot be opened to write
# flags that define a method (edge/methods.py) or the pose predictor (config viewport.predictor): never from the command line
FIXED = {'client': ('--tile-model', '--delivery', '--tile-quality-dir'), 'selector': ('--weight', '--policy'),
         'edge': ('--predict-base-s',)}


QUALITY_POLICIES = ('quality', 'visibility-quality')  # client buffer policies that need the tile quality model
BUFFER_DEFAULTS = {'unit': 'track', 'quality_score': 'max', 'quality_view_test': True, 'true_future_poses': False}  # old experiment configs lack the keys


def apply_overrides(cfg, sets):
    """cfg with each 'a.b=<json>' set: the key must exist and the new value has the old one's type (numbers are interchangeable)."""
    for s in sets:
        key, value = s.split('=', 1)
        *parents, leaf = key.split('.')
        d = cfg
        for k in parents:
            d = d[k]
        assert leaf in d, f'--set {key}: no such config key'
        try:
            new = json.loads(value)
        except json.JSONDecodeError:
            raise ValueError(f'--set {key}={value}: the value is JSON, a string needs quotes ({key}="{value}"; a bare off is not a string)') from None
        num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
        if not (num(new) and num(d[leaf])) and type(new) is not type(d[leaf]):
            raise ValueError(f'--set {key}={value}: config has {type(d[leaf]).__name__} {d[leaf]!r}, the override is {type(new).__name__}')
        d[leaf] = new
    return cfg


def method_own(cfg, m):
    """(buffer settings, tile quality model variant) of an effective config with `own` replaced by the method's (edge/methods.py)."""
    buf, variant = dict(cfg['buffer']), cfg['ml_tile_model']['variant']
    if buf['policy'] == 'own':
        buf.update(policy=m.buffer, **m.buffer_set)
    return buf, m.tile_model if variant == 'own' else variant


def effective_config(config, sets):
    cfg = yaml.safe_load(Path(config).read_text())
    cfg['buffer'] = BUFFER_DEFAULTS | cfg['buffer']
    cfg.setdefault('visibility', {'box': 'cell'})  # experiment configs before 2026-11-25: the cell boxes
    cfg.setdefault('ml_tile_model', {}).setdefault('variant', '')  # experiment configs before 2026-12-02: the scene's own tile quality model
    return apply_overrides(cfg, sets)


def spec_name(vis_box, variant=''):  # the exported tile quality model a client reads (client tile_quality_files, data/export_tile_model.py)
    return 'tile_model_online' + ('_extent' if vis_box == 'extent' else '') + (f'_{variant}' if variant else '') + '.json'


def effective_yaml(a, cfg):  # <run>/config.yaml: what was in force (comments of the source file are not kept)
    return f'# effective config of this run: {a.config} with overrides {a.set}\n' + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)


def run_dir(scene_dir, method, mbps, net_trace, viewers, path):
    return scene_dir / ('net_trace' if net_trace else f'{mbps}mbps') / method / (f'path{path}' if viewers == 1 else f'replay{path}')


@contextlib.contextmanager
def file_lock(path):
    with open(os.open(path, os.O_WRONLY | os.O_CREAT, 0o666), 'w') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def cpu_s(pid):
    """CPU-seconds a process has used (user + system), from /proc."""
    return sum(map(int, Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[11:13])) / os.sysconf('SC_CLK_TCK')


def server_dir_name(a, now: datetime) -> str:
    """server_<system>_p<first path>_<MMDD_HHMMSS>: two jobs of one scene and system that start in the same second
    play different paths (2026-11-20: 6 of 24 jobs died on the same name)."""
    return f'server_{a.method}_p{a.first_path}_{now:%m%d_%H%M%S}'


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', type=Path)
    p.add_argument('scene')
    p.add_argument('method', choices=METHODS)
    p.add_argument('--caps', type=int, nargs='+', default=[0], help='fixed caps, Mbit/s; with --net-trace none (folder net_trace)')
    p.add_argument('--paths', type=int, required=True, help='runs first-path, first-path + 1, ..., played one after another')
    p.add_argument('--viewers', type=int, default=1, help='viewers at once per run (multiple clients); 1 = single client')
    p.add_argument('--first-path', type=int, default=0)
    p.add_argument('--slot', type=int, default=0)
    p.add_argument('--alone', action='store_true', help='nothing else streams on the machine: more than 43 viewers may use the ports of the next slots (the scalability experiment)')
    p.add_argument('--gpu', type=int, nargs='+', help='server-ranked: one Gaussian selector per GPU listed; viewer u ranks on selector u mod n (one selector cannot rank 10 viewers of a large scene within a tick)')
    p.add_argument('--bin', type=Path, help='pinned binaries (edge/pin_binaries.sh); default: build the current source')
    p.add_argument('--config', type=Path, default=G / 'config' / 'gsmoqt.yaml')
    p.add_argument('--trace-set', default='users30', help='camera paths data/traces/<scene>_<trace set>/u<k>.json')
    p.add_argument('--net-trace', nargs='+', default=[], help='viewer i replays file i mod count instead of a fixed cap')
    p.add_argument('--set', action='append', default=[], metavar='KEY=JSON', help="config override, e.g. client.priority_loop_ms=200 or buffer.policy=\"lru\" (an experiment variant's)")
    p.add_argument('--variant', default='', help='the experiment variant this run belongs to (recorded in run.json)')
    p.add_argument('--buffer', nargs=2, metavar=('POLICY', 'MB'), help='shorthand for --set of buffer.enabled, policy and limit_mb (off 0: no limit); for one-off checks')
    p.add_argument('--buffer-quality-score', choices=('max', 'mean', 'max-held', 'mean-held'), help='shorthand for --set buffer.quality_score')
    p.add_argument('--buffer-true-future-poses', action='store_true', help='shorthand for --set buffer.true_future_poses=true')
    p.add_argument('--client-flags', default='')
    p.add_argument('--selector-flags', default='')
    p.add_argument('--edge-flags', default='')
    p.add_argument('--start-after-file', type=Path, help='viewers start once this file exists (edge/oneshot.sh LIVE=1)')
    a = p.parse_args(argv)
    if a.buffer:
        a.set += [f'buffer.enabled={json.dumps(a.buffer[0] != "off")}', f'buffer.policy={json.dumps(a.buffer[0])}', f'buffer.limit_mb={float(a.buffer[1])}']
    if a.buffer_quality_score:
        a.set.append(f'buffer.quality_score={json.dumps(a.buffer_quality_score)}')
    if a.buffer_true_future_poses:
        a.set.append('buffer.true_future_poses=true')
    return a


class Run:
    def __init__(self, a):
        self.a = a
        self.cfg = c = effective_config(a.config, a.set)
        self.m = METHODS[a.method]
        self.client_ranked = self.m.internal in CLIENT_RANKED
        codec = c['transport']['codec']
        self.codec = codec
        self.coding = 'raw' if codec['name'] != 'spz' else f"spz{codec['sh1_bits']}-{codec['sh_rest_bits']}"
        self.bwe, self.vp = c['bandwidth']['estimator'], c['viewport']['predictor']
        self.relay_cc = 'oracle' if self.bwe == 'known' else 'bbr'
        self.rtt_sr, self.delay, self.loss = c['network']['server_relay_rtt_ms'], c['network']['delay_ms'], c['network']['loss_pct']
        self.buf, self.tm_variant = method_own(c, self.m)
        self.vis_box = c['visibility']['box']
        self.session_s, self.fps = c['camera_paths']['session_s'], c['camera_paths']['fps']
        self.tick_s, self.streams = c['server']['tick_s'], c['server']['streams_per_group']
        self.margin, self.startup = c['server']['send_margin'], c['server']['startup_timeout_s']
        self.stall_s, self.stall_cpu_s = c['server']['stall_s'], c['server']['stall_cpu_s']
        self.loop_ms = c['client']['priority_loop_ms' if self.client_ranked else 'pose_loop_ms']
        self.join_gap_s = c['client']['join_gap_s']
        self.rows = c['transport']['gaussians_per_object']
        self.data = dataset(a.scene, a.method, self.coding)
        self.quality_dir = dataset(a.scene, 'single_order', self.coding)  # one tile quality model for every method's buffer
        self.check()
        self.port_edge, self.port_view = 4440 + 100 * a.slot, 4490 + 100 * a.slot
        self.scene_dir = a.runs.resolve() / a.scene
        self.srv = self.scene_dir / server_dir_name(a, datetime.now())
        self.socks = [Path(f'/tmp/round_scheduler_{os.getpid()}_{k}.sock') for k in range(len(a.gpu or ()))]
        self.procs = []  # every process this run started; stop() ends them all
        self.shaped = set()
        if a.bin:
            self.bin = a.bin.resolve()
            self.commit = (self.bin / 'COMMIT').read_text().replace('\n', ' ')
        else:
            subprocess.run(['cargo', 'build', '--release', '-q', '--bin', 'client', '--bin', 'origin-edge', '--bin', 'relay'],
                           cwd=G.parent, env=os.environ | {'CXX': 'g++-12'}, check=True)
            self.bin = G.parent / 'target' / 'release'
            self.commit = subprocess.run(['git', '-C', str(G.parent), 'describe', '--always', '--dirty'],
                                         capture_output=True, text=True).stdout.strip()
        self.py = self.bin / 'py' if (self.bin / 'py').is_dir() else G  # pinned selector and scripts, else the live ones

    def check(self):
        a = self.a
        assert self.bwe in ('known', 'quic', 'harmonic', 'ewma'), self.bwe
        assert isinstance(self.buf['policy'], str), f"buffer.policy {self.buf['policy']!r}: quote off in YAML (a bare off is false)"
        assert self.vp in ('current', 'linear'), self.vp
        assert a.viewers <= 43 or a.alone, 'at most 43 viewers per slot: more would reach the next slot\'s ports (--alone: nothing else runs)'
        assert 4490 + 100 * a.slot + a.viewers <= 8494, 'viewer ports must stay within the shaper\'s (gsmoqt-shape: up to 8494)'
        assert len(a.caps) == 1 or a.viewers * (a.first_path + a.paths) <= 100, 'viewer ids of one cap must stay below the next cap\'s (100 per cap)'
        for kind, flags in FIXED.items():
            given = [f for f in shlex.split(getattr(a, f'{kind}_flags')) if f.split('=')[0] in flags]
            assert not given, f'--{kind}-flags {given}: set by edge/methods.py or the config'
        assert (self.data / 'catalog.json').exists(), f'no dataset {self.data}'
        if self.relay_cc == 'oracle' and len(a.caps) > 1:
            sys.exit('bandwidth.estimator known: the relay\'s oracle rate and the selector\'s known rate are set at start, one cap per server')
        if a.net_trace and self.relay_cc == 'oracle' and len(set(a.net_trace)) > 1:
            sys.exit('the relay\'s oracle follows one trace: one trace per run, or bandwidth.estimator quic')
        if a.net_trace and self.bwe == 'known' and not self.client_ranked:
            sys.exit('server-ranked methods with bandwidth.estimator known budget at a constant cap, not the trace')
        if self.buf['enabled'] and self.buf['unit'] != 'track':  # the viewers would refuse it one by one after the server is up
            assert self.client_ranked and self.buf['policy'] in QUALITY_POLICIES and self.buf['quality_score'].endswith('-held'), \
                f"buffer.unit {self.buf['unit']}: client-ranked methods with policy quality or visibility-quality and quality_score max-held or mean-held"
        if self.buf['enabled'] and self.buf['policy'] in QUALITY_POLICIES:
            assert self.m.internal != 'moqsplat', 'MoQSplat has no tiles: no buffer replacement by tile quality'
        # the exported tile quality model must be where each client reads it: the method's dataset (ranking), the buffer's
        spec = spec_name(self.vis_box, self.tm_variant)
        dirs = [self.data] * ('--tile-model online' in self.m.client) + [self.quality_dir] * (self.buf['enabled'] and self.buf['policy'] in QUALITY_POLICIES)
        assert all((d / spec).exists() for d in dirs), f'no {spec} in {dirs} (data/export_tile_model.py)'
        assert dirs or not self.tm_variant, f'ml_tile_model.variant {self.tm_variant}: {a.method} with this buffer reads no tile quality model'
        if not self.client_ranked and (a.gpu is None or len(set(a.gpu)) != len(a.gpu)):
            sys.exit('--gpu: the Gaussian selectors need one GPU each')
        for t in a.net_trace:
            assert Path(t).is_file(), t

    # ---- processes and shaping -------------------------------------------------------------------------------------
    def start(self, log, cmd, cwd=G.parent, env=None):  # the relay reads apps/relay/cert/ from here (a pin: bin/, which holds a copy)
        # tokio's worker count of our Rust programs (else one per logical core each, 64)
        workers = self.cfg.get('runtime', {}).get(Path(cmd[0]).name)
        env = (env or {}) | ({'TOKIO_WORKER_THREADS': str(workers)} if workers else {})
        p = subprocess.Popen(cmd, cwd=cwd, env=os.environ | env, stdout=open(log, 'w'), stderr=subprocess.STDOUT,
                             start_new_session=True)
        p.role = Path(log).stem
        self.procs.append(p)
        return p

    def sample(self, stop):  # once a second, every process of this server and its viewers -> self.usage (written by write_usage)
        u = self.usage
        k = 0
        while not stop.is_set():
            server_rss = 0
            for p in list(self.procs):
                try:
                    st = Path(f'/proc/{p.pid}/status').read_text()
                    rss = int(next(l.split()[1] for l in st.splitlines() if l.startswith('VmRSS'))) / 1e6
                    read = int(next(l.split()[1] for l in Path(f'/proc/{p.pid}/io').read_text().splitlines() if l.startswith('read_bytes'))) / 1e9
                    cpu = cpu_s(p.pid)
                except (FileNotFoundError, ProcessLookupError, StopIteration, PermissionError):
                    continue
                r = u['procs'].setdefault(p.pid, {'role': p.role, 'peak_rss_gb': 0, 'gpu_peak_gb': 0, 'cpu_s': 0, 'disk_read_gb': 0})
                r.update(peak_rss_gb=max(r['peak_rss_gb'], rss), cpu_s=cpu, disk_read_gb=read)
                if p.role != 'view':
                    server_rss += rss
            u['server_peak_rss_gb'] = max(u['server_peak_rss_gb'], server_rss)
            u['load_max'] = max(u['load_max'], float(Path('/proc/loadavg').read_text().split()[0]))
            if not self.client_ranked and k % 2 == 0:
                try:
                    out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10).stdout
                    for line in out.splitlines():
                        pid, mb = (int(x) for x in line.split(','))
                        if pid in u['procs']:
                            u['procs'][pid]['gpu_peak_gb'] = max(u['procs'][pid]['gpu_peak_gb'], mb / 1024)
                except (subprocess.TimeoutExpired, ValueError):  # a reading lost, never the sampler
                    pass
            k += 1
            stop.wait(1)

    def write_usage(self):
        u = self.usage
        rows = ['role,pid,peak_rss_gb,gpu_peak_gb,cpu_s,disk_read_gb'] + [
            f"{r['role']},{pid},{r['peak_rss_gb']:.2f},{r['gpu_peak_gb']:.2f},{r['cpu_s']:.0f},{r['disk_read_gb']:.2f}" for pid, r in u['procs'].items()]
        (self.srv / 'usage.csv').write_text('\n'.join(rows) + '\n')
        server = self.server_usage()
        views = [r for r in list(u['procs'].values()) if r['role'] == 'view']
        summary = {'scene': self.a.scene, 'method': self.a.method, 'client_ranked': self.client_ranked, 'runs': len(views),
                   'server_up_s': u.get('server_up_s'), 'start_cores': u.get('start_cores'),
                   'prefetch_s': u.get('prefetch_s'), 'prefetch_disk_gb': u.get('prefetch_disk_gb'), 'tiles_prefetch_s': u.get('tiles_prefetch_s'), 'tiles_disk_gb': u.get('tiles_disk_gb'), 'stage_min_cpu_s': u.get('stage_min_cpu_s'), 'life_s': round(time.time() - u['t0']), 'server_peak_rss_gb': round(u['server_peak_rss_gb'], 2),
                   'selectors': 0 if self.client_ranked else len(self.socks),
                   # per GPU: each selector has a GPU of its own
                   'server_gpu_peak_gb': round(max((r['gpu_peak_gb'] for r in server), default=0), 2),
                   'server_cpu_cores': round(sum(r['cpu_s'] for r in server) / max(time.time() - u['t0'], 1), 2),
                   'server_disk_read_gb': round(sum(r['disk_read_gb'] for r in server), 2),
                   'viewer_peak_rss_gb': round(max((r['peak_rss_gb'] for r in views), default=0), 2),
                   'viewer_cpu_cores': round(sum(r['cpu_s'] for r in views) / max(len(views) * self.session_s, 1), 2), 'load_max': u['load_max']}
        (self.srv / 'usage.json').write_text(json.dumps(summary, indent=1) + '\n')

    def server_usage(self):
        return [r for r in list(self.usage['procs'].values()) if r['role'] != 'view']

    def server_cpu_by_role(self):
        cpu = {}
        for r in self.server_usage():
            cpu[r['role']] = cpu.get(r['role'], 0) + r['cpu_s']
        return cpu

    def write_run_usage(self, out, cpu0, t0):
        """<run>/server_usage.json: the server programs' CPU-seconds during this run, per role (the shared server's
        usage.json covers its whole life); the sampler reads once a second."""
        cpu = {k: round(v - cpu0.get(k, 0), 1) for k, v in self.server_cpu_by_role().items()}
        wall = time.time() - t0
        (out / 'server_usage.json').write_text(json.dumps({'wall_s': round(wall, 1), 'cpu_s': cpu, 'server_cpu_cores': round(sum(cpu.values()) / wall, 2)}, indent=1) + '\n')

    def wait_file(self, path, proc):
        # A stage whose server programs together use under stall_cpu_s CPU-seconds in stall_s seconds is stuck, not slow
        # (a start-up deadlocked on flow control: 0.65 CPU-s per 60 s; the least busy working start-up: about 19), and
        # fails then instead of at startup_timeout_s. CPU read from /proc here, not from the sampler (it may wait on nvidia-smi).
        seen, cpu = {}, []  # pid -> its last CPU-seconds; their sum, one a second
        for _ in range(self.startup):
            if path.exists():
                windows = [b - a for a, b in zip(cpu, cpu[self.stall_s:])]
                stage = path.parent.name if path.name == 'READY' else 'selector'  # edge/READY, publisher/READY, or a selector's socket
                self.usage.setdefault('stage_min_cpu_s', {})[stage] = round(min(windows), 1) if windows else None
                return
            for p in [q for q in self.procs if q.role != 'view'] + [proc]:
                if p.poll() is not None and (p is proc or p.returncode):
                    raise RuntimeError(f'{p.role} exited ({p.returncode}) before {path} was written (its log: {p.role}.log)')
            for p in self.procs:
                if p.role != 'view':
                    with contextlib.suppress(FileNotFoundError, ProcessLookupError):
                        seen[p.pid] = cpu_s(p.pid)
            cpu.append(sum(seen.values()))
            if len(cpu) > self.stall_s and cpu[-1] - cpu[-1 - self.stall_s] < self.stall_cpu_s:
                raise RuntimeError(f'stuck waiting for {path}: the server used {cpu[-1] - cpu[-1 - self.stall_s]:.1f} CPU-s in {self.stall_s} s')
            time.sleep(1)
        raise RuntimeError(f'timeout waiting for {path}')

    def end(self, procs):
        for p in procs:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
        for p in procs:
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()

    def stop(self):
        self.end(self.procs)
        for port in list(self.shaped):
            self.unshape(port)
        for s in self.socks:
            s.unlink(missing_ok=True)

    def shape(self, port, mbps, delay, loss, queue_kb):
        if not self.cfg['network']['shape']:
            return
        subprocess.run(SHAPE + ['set', str(port), str(mbps), str(delay), str(loss), f'{queue_kb}kb'], check=True)
        self.shaped.add(port)

    def unshape(self, port):
        if not self.cfg['network']['shape']:
            return
        subprocess.run(SHAPE + ['clear', str(port)])
        self.shaped.discard(port)

    def queue_kb(self, mbps, rtt_ms):  # fixed caps: rate x round trip; network.queue_kb without a round trip
        if rtt_ms <= 0:
            return self.cfg['network']['queue_kb']
        return min(max(mbps * rtt_ms // 8, 3), 10000)

    # ---- server ----------------------------------------------------------------------------------------------------
    def relay(self, name, port, flags, viewer_ports=()):
        cmd = [str(self.bin / 'relay'), '--port', str(port)] + flags
        if viewer_ports:
            cmd += ['--extra-ports', ','.join(map(str, viewer_ports)), '--cache-stats-dir', str(self.srv / 'relay_cache_stats'),
                    '--conn-log', str(self.srv / 'conn_log.csv')]
            if self.client_ranked:  # only the priority check's applied part reads it (client-ranked); 20 GB per server-ranked server
                cmd += ['--send-log', str(self.srv / 'send_log.csv')]
        return self.start(self.srv / f'{name}.log', cmd, env={'RUST_LOG': 'warn'})

    def publisher(self, name, port, flags=()):
        return self.start(self.srv / f'{name}.log', [str(self.bin / 'origin-edge'), '-c', 'publish-namespace', '--namespace', 'mymoqtail',
                                                     '--server', f'moqt://127.0.0.1:{port}', '--no-cert-validation', *flags],
                          env={'RUST_LOG': 'warn', 'MOQ_DATASET_DIR': str(self.data), 'MOQ_OBJECT_ROWS': str(self.rows)})

    def cc_flags(self):
        if self.relay_cc != 'oracle':
            return []
        if self.a.net_trace:
            return ['--cc', 'oracle', '--oracle-trace', str(Path(self.a.net_trace[0]).resolve())]
        return ['--cc', 'oracle', '--oracle-rate-mbps', str(self.a.caps[0])]

    def server_relay_delay(self):
        if self.rtt_sr:
            self.shape(self.port_edge, 10000, self.rtt_sr, 0, self.queue_kb(10000, self.rtt_sr))

    def free_ports(self, ports):  # an earlier run's relays may still be exiting
        for _ in range(10):
            busy = subprocess.run(['ss', '-uln'], capture_output=True, text=True).stdout
            used = [p for p in ports if f':{p} ' in busy]
            if not used:
                return
            time.sleep(1)
        raise RuntimeError(f'relay ports in use: {used}')

    def prefetch(self, source=True):  # read the scene into the page cache, each 1 MB chunk from the disk paced to PREFETCH_MB_S
        def disk_read():
            return int(next(l.split()[1] for l in Path('/proc/self/io').read_text().splitlines() if l.startswith('read_bytes')))
        d0 = disk_read()
        files = sorted(self.data.rglob('*'))
        if source and not self.client_ranked:  # the Gaussian selector reads the source scene, outside the dataset (scheduler.py)
            files.append(Path(json.loads((self.data / 'catalog.json').read_text())['source_ply']))
        for f in files:
            if f.is_file():
                with open(f, 'rb') as h:
                    t, d = time.time(), disk_read()
                    while h.read(1 << 20):
                        time.sleep(max(0, (disk_read() - d) / (PREFETCH_MB_S * 1e6) - (time.time() - t)))
                        t, d = time.time(), disk_read()
        return (disk_read() - d0) / 1e9

    def start_server(self):
        a = self.a
        viewer_ports = [self.port_view + i for i in range(a.viewers)]
        self.free_ports([self.port_edge, *viewer_ports])
        for p in [self.port_edge, *viewer_ports]:
            self.unshape(p)
        cat = json.loads((self.data / 'catalog.json').read_text())
        self.decoded_ply = ''
        if self.client_ranked:
            c = cat.get('coding')
            got = f"spz{c['sh1_bits']}-{c['sh_rest_bits']}" if c else 'raw'
            assert got == self.coding, f'dataset {self.data} is coded {got}, config says {self.coding}'
            self.relay('relay_viewers', self.port_edge, self.cc_flags() + ['--bbr-first-connections', '1', '--cache-expiration-minutes', str(self.cfg['server']['relay_cache_minutes'])], viewer_ports)
            time.sleep(2)
            fill = self.cfg['server']['relay_fill']
            if fill != 'full':  # the fill, or what the relay asks the publisher for, crosses the server-relay link as it is during a run
                self.server_relay_delay()
            publisher = self.publisher('publisher', self.port_edge, ['--send-policy', 'base_first', *['--publish-tracks'] * (fill != 'none'), '--log-dir', str(self.srv / 'publisher')])
            if fill == 'full':
                self.wait_file(self.srv / 'publisher' / 'READY', publisher)  # every track of the catalog PUBLISHed, and the relay reports each one's last object
                self.server_relay_delay()
            else:
                time.sleep(2 if fill == 'none' else self.cfg['server']['fill_head_start_s'])  # none: the publisher has announced its namespace by then
            return
        edge_codec = []
        if self.codec['name'] == 'spz':
            b1, b2 = self.codec['sh1_bits'], self.codec['sh_rest_bits']
            edge_codec = ['--codec', 'spz', '--sh1-bits', str(b1), '--sh-rest-bits', str(b2)]
            coded = sorted(DATA.glob(f'{a.scene}_*_spz{b1}-{b2}/catalog.json'))
            assert coded, f'no SPZ-coded dataset of {a.scene} with its decoded scene'
            self.decoded_ply = json.loads(coded[0].read_text())['decoded_ply']
        self.server_relay_delay()  # the relay's own port carries only the sender's connection
        self.relay('relay_viewers', self.port_edge, self.cc_flags() + ['--bbr-first-connections', '1', '--cache-size', '8'], viewer_ports)
        time.sleep(2)
        (self.srv / 'edge').mkdir()
        for s in self.socks:
            s.unlink(missing_ok=True)
        sel_bw = ['--known-mbps', str(a.caps[0])] if self.bwe == 'known' else ['--bw-in-request']
        buf = ['--buffer-horizon-s', str(self.cfg['viewport']['client_horizon_s'])] if self.buf['enabled'] else []
        vis = ['--visibility-box', self.vis_box] if self.vis_box != 'cell' else []
        sels = [self.start(self.srv / f'{selector_role(k)}.log',
                           [self.cfg['machine']['python'], str(self.py / 'edge' / 'scheduler.py'), '--catalog', str(self.data), '--policy', self.m.internal,
                            *sel_bw, '--margin', str(self.margin), '--tick', str(self.tick_s), *shlex.split(self.m.selector),
                            *shlex.split(a.selector_flags), *buf, *vis, '--socket', str(sock), '--log-dir', str(self.srv / 'edge' / 'selector'),
                            '--trace', str(DATA / 'traces' / f'{a.scene}_{a.trace_set}' / f'u{a.first_path}.json')],  # its warm-up pose
                           cwd=G, env={'CUDA_VISIBLE_DEVICES': str(gpu), 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
                                       # idle OpenMP threads sleep (OpenMP spec OMP_WAIT_POLICY): Intel OpenMP spins them
                                       # 200 ms after each call, and a request every ~100 ms kept 15 cores busy per selector
                                       'OMP_WAIT_POLICY': 'passive'})
                for k, (gpu, sock) in enumerate(zip(a.gpu, self.socks))]
        for sock, sel in zip(self.socks, sels):
            self.wait_file(sock, sel)
        # again, just before the sender reads the tiles: under the unit's memory limit the page cache can lose them while
        # the selectors load (Setting B sanity check 2026-11-19: Rubble's tiles read from the disk, load 184)
        with file_lock(PREFETCH_LOCK):
            t0 = time.time()
            self.usage.update(tiles_disk_gb=round(self.prefetch(source=False), 1), tiles_prefetch_s=round(time.time() - t0))
        edge_bw = {'known': [], 'quic': ['--bw-source', 'relay']}.get(self.bwe, ['--bw-source', 'client'])
        predict = ['--predict-base-s', str(self.tick_s)] if self.vp == 'linear' else []
        edge = self.start(self.srv / 'edge.log', [str(self.bin / 'origin-edge'), '-c', 'edge', '--server', f'moqt://127.0.0.1:{self.port_edge}',
                                                  '--dataset', str(self.data), '--no-cert-validation', '--selector-sockets', ','.join(map(str, self.socks)),
                                                  '--row-bytes', str(cat['row_bytes']), '--batch', str(self.rows), '--tick-ms', str(round(self.tick_s * 1000)),
                                                  '--streams', str(self.streams), '--log-dir', str(self.srv / 'edge'), *edge_codec, *edge_bw, *predict,
                                                  *shlex.split(a.edge_flags)])
        self.wait_file(self.srv / 'edge' / 'READY', edge)  # the sender holds every tile

    # ---- viewers ---------------------------------------------------------------------------------------------------
    def session_paths(self):
        src = DATA / 'traces' / f'{self.a.scene}_{self.a.trace_set}'
        self.npaths = len(list(src.glob('u*.json')))
        self.tdir = src / f'session_{self.session_s}s'
        self.tdir.mkdir(exist_ok=True)
        n = round(self.session_s * self.fps)
        v = self.a.viewers
        for g in range(v * self.a.first_path, v * (self.a.first_path + self.a.paths)):
            k = g % self.npaths
            out = self.tdir / f'u{k}.json'
            if out.exists():
                continue
            d = json.loads((src / f'u{k}.json').read_text())
            assert len(d['frames']) >= n, f'path {src}/u{k}.json: {len(d["frames"])} frames, session needs {n}'
            d['frames'] = d['frames'][:n]
            tmp = out.with_suffix(f'.{os.getpid()}.tmp')
            tmp.write_text(json.dumps(d))
            tmp.replace(out)

    def viewer_args(self, mbps):
        if self.client_ranked:
            args = ['-c', 'client-ranked', '--catalog', str(self.data / 'catalog.json'), '--namespace', 'mymoqtail', *shlex.split(self.m.client)]
            if self.vp == 'linear':
                args += ['--predict-base-s', str(self.loop_ms / 1000)]
        else:
            args = ['-c', 'server-ranked', '--catalog', str(self.data / 'catalog.json')]
        args += ['--transport', 'quic', '--loop-ms', str(self.loop_ms)]
        if self.vis_box != 'cell':  # the flag only when not the default: older command lines stay as they were
            args += ['--visibility-box', self.vis_box]
        if self.tm_variant:
            args += ['--tile-model-variant', self.tm_variant]
        if self.bwe in ('harmonic', 'ewma'):
            args += ['--bw-estimator', self.bwe]
        if self.buf['enabled']:
            args += ['--buffer-mb', str(self.buf['limit_mb']), '--buffer-policy', self.buf['policy'],
                     '--buffer-horizon-s', str(self.cfg['viewport']['client_horizon_s'])]
            if self.buf['true_future_poses']:
                args.append('--buffer-true-future-poses')
            if self.buf['unit'] != 'track':  # the flag only when not the default, as below
                args += ['--buffer-unit', self.buf['unit']]
            if self.buf['policy'] in QUALITY_POLICIES:
                args += ['--tile-quality-dir', str(self.quality_dir), '--buffer-quality-score', self.buf['quality_score']]
                if not self.buf['quality_view_test']:  # the flag only when off: every other command line, and an older client, stay as they were
                    args += ['--buffer-quality-view-test', 'false']
        return args + shlex.split(self.a.client_flags)

    def link_knowledge(self):
        budget = ('quic' if self.a.method == 'lts_like' else 'none') if self.client_ranked else self.bwe
        return {('oracle', 'known'): 'full knowledge (oracle rate in QUIC)', ('oracle', 'none'): 'full knowledge (oracle rate in QUIC)',
                ('bbr', 'known'): 'mixed: QUIC BBR, budget at known MBPS', ('bbr', 'none'): 'estimated: QUIC BBR',
                ('bbr', 'quic'): 'estimated: QUIC BBR bandwidth estimate from the relay', ('oracle', 'quic'): 'full knowledge (oracle rate in QUIC)'}.get((self.relay_cc, budget), f'estimated: QUIC BBR, budget from {budget}')

    def monitor(self, out, stop):  # once a second: the shaper's counters, the machine load and the kernel's UDP counters
        # (RcvbufErrors: datagrams dropped because a socket's receive buffer was full; machine-wide, a GSO batch counts
        # once), and per socket of this user (relay, server, clients) its queued receive bytes and drops
        # (udp_sockets.log), until stop is set
        uid = str(os.getuid())
        with open(out / 'tc_stats.log', 'w') as tc, open(out / 'loadavg.log', 'w') as la, open(out / 'udp_stats.log', 'w') as udp, \
                open(out / 'udp_sockets.log', 'w') as sk:
            sk.write('t_s port rx_queue_bytes drops\n')
            while not stop.is_set():
                t = f'{time.time():.3f}'
                tc.write(t + '\n' + subprocess.run(['tc', '-s', 'qdisc', 'show'], capture_output=True, text=True).stdout)
                la.write(f'{t} {Path("/proc/loadavg").read_text()}')
                udp.write(t + ' ' + ' | '.join(line for line in Path('/proc/net/snmp').read_text().splitlines() if line.startswith('Udp:')) + '\n')
                for f in ('/proc/net/udp', '/proc/net/udp6'):
                    for c in (row.split() for row in Path(f).read_text().splitlines()[1:]):
                        if c[7] == uid:
                            sk.write(f'{t} {int(c[1].rsplit(":", 1)[1], 16)} {int(c[4].split(":")[1], 16)} {c[-1]}\n')
                stop.wait(1)

    def run_dir(self, mbps, path):
        return run_dir(self.scene_dir, self.a.method, mbps, self.a.net_trace, self.a.viewers, path)

    def stream_run(self, mbps, path):
        a = self.a
        out = self.run_dir(mbps, path)
        out.mkdir(parents=True)
        (out / 'server').symlink_to(os.path.relpath(self.srv, out))
        first = 100 * a.caps.index(mbps) + a.viewers * path
        ports = [self.port_view + i for i in range(a.viewers)]
        traces = [a.net_trace[(a.viewers * path + i) % len(a.net_trace)] for i in range(a.viewers)] if a.net_trace else []
        replay = [sys.executable, str(self.py / 'shaper' / 'net_trace_replay.py')]
        trace_args = ['--loss', str(self.loss), '--delay', str(self.delay), '--queue-kb', str(self.cfg['network']['queue_kb'])]
        queue = None if a.net_trace else self.queue_kb(mbps, self.delay)
        for i, port in enumerate(ports):
            if a.net_trace and self.cfg['network']['shape']:  # the link starts on the trace's first step, before the viewer connects
                subprocess.run([*replay, str(port), traces[i], '--set-first', *trace_args], check=True)
                self.shaped.add(port)
            else:
                self.shape(port, mbps, self.delay, self.loss, queue)
        stop = threading.Event()
        mon = threading.Thread(target=self.monitor, args=(out, stop), daemon=True)
        cap_procs = []
        try:
            mon.start()
            cap_procs.append(self.start(out / 'monitor.log', [sys.executable, str(self.py / 'edge' / 'run_monitor.py'), str(out), str(self.srv),
                                                              str(os.getpid()), *map(str, ports), str(self.port_edge)], cwd=G))
            clients = []
            for i, port in enumerate(ports):
                time.sleep(self.join_gap_s if i else 0)
                u, k = first + i, (a.viewers * path + i) % self.npaths
                vd = out / f'viewer_{u}'
                vd.mkdir()
                (vd / 'trace_source').write_text(f'{DATA}/traces/{a.scene}_{a.trace_set}/u{k}.json\n')
                (vd / 'trace_path').write_text(f'{self.tdir}/u{k}.json\n')
                if a.net_trace:
                    nt = Path(traces[i]).resolve()
                    (vd / 'net_trace_path').write_text(f'{nt}\n')
                    if self.cfg['network']['shape']:
                        cap_procs.append(self.start(vd / 'net_trace.log', [*replay, str(port), str(nt), '--log', str(vd / 'net_trace_applied.csv'), *trace_args], cwd=G))
                sid = [] if self.client_ranked else ['--sid', str(u)]
                clients.append(self.start(vd / 'view.log', [str(self.bin / 'client'), *self.viewer_args(mbps), *sid, '--server', f'moqt://127.0.0.1:{port}',
                                                            '--no-cert-validation', '--fps', str(self.fps), '--width', str(self.cfg['render']['width']),
                                                            '--height', str(self.cfg['render']['height']), '--save-frame-dir', str(vd)],
                                          env={'MOQ_TRACE_PATH': str(self.tdir / f'u{k}.json')}))
            cap_procs += clients
            deadline = time.time() + self.session_s + 60
            for c in clients:
                try:
                    c.wait(max(deadline - time.time(), 0.1))
                except subprocess.TimeoutExpired:
                    raise RuntimeError(f'viewers still running after {self.session_s + 60} s')
        finally:
            stop.set()
            mon.join()
            self.end(cap_procs)
            for port in ports:
                self.unshape(port)
        for i in range(a.viewers):  # a viewer that received nothing (the server never served it) is a failure, not a result
            arr = out / f'viewer_{first + i}' / 'arrivals.csv'
            if not arr.exists() or len(arr.read_text().splitlines()) < 2:
                raise RuntimeError(f'no data received: {arr.parent}')
        run = {'scene': a.scene, 'method': self.m.internal, 'paper_method': a.method, 'mbps': mbps, 'edges': 1, 'users_per_edge': a.viewers,
               'users': a.viewers, 'catalog': str(self.data / 'catalog.json'), 'gpu': a.gpu, 'date': datetime.now().astimezone().isoformat(timespec='seconds'),
               'dataset_suffix': self.m.suffix, 'binaries': str(self.bin), 'binaries_commit': self.commit,
               'client_flags': ' '.join(self.viewer_args(mbps)), 'selector_flags': f'{self.m.selector} {a.selector_flags}'.strip(),
               'decoded_ply': self.decoded_ply, 'viewer_ports': ' '.join(map(str, ports)), 'first_user': first,
               'edge_relay_ports': str(self.port_edge), 'net_trace': ' '.join(a.net_trace), 'net_loss': str(self.loss), 'net_delay': str(self.delay),
               'bw_estimator': self.bwe, 'viewport_predictor': self.vp, 'trace_set': a.trace_set, 'session_s': self.session_s,
               'server_relay_rtt_ms': self.rtt_sr, 'relay_cc': self.relay_cc, 'link_knowledge': self.link_knowledge(),
               'payload_share': self.cfg['network']['payload_share'], 'tick_s': self.tick_s, 'streams': self.streams,
               'worker_threads': self.cfg.get('runtime', {}),
               'send_margin': self.margin, 'queue_kb': queue, 'buffer_enabled': self.buf['enabled'], 'buffer_mb': self.buf['limit_mb'],
               'tile_model_variant': self.tm_variant, 'buffer_policy': self.buf['policy'], 'buffer_unit': self.buf['unit'], 'buffer_quality_score': self.buf['quality_score'] if self.buf['enabled'] and self.buf['policy'] in QUALITY_POLICIES else None, 'buffer_quality_view_test': self.buf['quality_view_test'] if self.buf['enabled'] and self.buf['policy'] in QUALITY_POLICIES else None, 'buffer_true_future_poses': self.buf['true_future_poses'], 'client_horizon_s': self.cfg['viewport']['client_horizon_s'],
               'client_loop_ms': self.loop_ms, 'variant': a.variant, 'config_overrides': a.set, 'run_script': __file__}
        (out / 'run.json').write_text(json.dumps(run, indent=1))
        (out / 'config.yaml').write_text(effective_yaml(a, self.cfg))
        (out / 'DONE').write_text('done\n')

    def main(self):
        a = self.a
        runs = [(c, p) for c in a.caps for p in range(a.first_path, a.first_path + a.paths) if not (self.run_dir(c, p) / 'DONE').exists()]
        if not runs:
            return
        assert len(runs) == 1 or self.cfg['server']['relay_fill'] == 'full' or not self.client_ranked, 'server.relay_fill: only the first run of a server meets the relay as set; one run per server (job_per_path)'
        for c, p in runs:  # an earlier failed run
            if self.run_dir(c, p).exists():
                shutil.rmtree(self.run_dir(c, p))
        self.session_paths()
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        self.srv.mkdir(parents=True)
        self.usage = {'t0': time.time(), 'procs': {}, 'server_peak_rss_gb': 0, 'load_max': 0}
        stop = threading.Event()
        sampler = threading.Thread(target=self.sample, args=(stop,), daemon=True)
        sampler.start()
        try:
            t_wait = time.time()
            with file_lock(PREFETCH_LOCK):
                t0 = time.time()
                waited = t0 - t_wait
                gb = self.prefetch()
            self.usage.update(prefetch_s=round(time.time() - t0), prefetch_disk_gb=round(gb, 1))
            print(f'{a.scene}: {gb:.1f} GB of the scene read from the disk in {time.time() - t0:.0f} s', flush=True)
            # a start-up runs beside the streaming lanes, server-ranked ones too (a Campus one: about 7 cores for 190 s)
            t0 = self.usage['t0'] = time.time()
            self.start_server()
            up = time.time() - t0
            procs = self.server_usage()
            self.usage.update(server_up_s=round(up), start_cores=round(sum(r['cpu_s'] for r in procs) / max(up, 1), 2) if procs else None)
            print(f'{a.scene} {a.method}: server up in {up:.0f} s (waited {waited:.0f} s for the disk)', flush=True)
            for k, (mbps, path) in enumerate(runs):
                if k and not self.client_ranked:
                    time.sleep(SESSION_END_S)
                while a.start_after_file and not a.start_after_file.exists():
                    time.sleep(0.2)
                t0, cpu0 = time.time(), self.server_cpu_by_role()
                self.stream_run(mbps, path)
                self.write_run_usage(self.run_dir(mbps, path), cpu0, t0)
                print(f'{a.scene} {mbps}mbps {a.method} path{path}: {time.time() - t0:.0f} s', flush=True)
        finally:
            stop.set()
            sampler.join()
            self.write_usage()
            self.stop()

if __name__ == '__main__':
    Run(parse()).main()
