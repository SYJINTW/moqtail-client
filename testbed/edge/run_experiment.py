"""Streams one experiment from its config alone: every scene, system, viewer count, cap or network trace, camera path set, variant
(a named set of config overrides), lane and GPU is a key of the config's `experiment:` section (keys documented in
config/gsmoqt.yaml). Expands it to jobs (one edge/run_round.py server each), runs the lanes, checks each job's runs.

  python3 edge/run_experiment.py <experiment folder | its scripts/config.yaml> [--sanity] [--variants v10 ...] [--own-pin] [--dry-run]

--sanity: the first `sanity_paths` paths (replays) of every job, and only the `sanity_variants`. --variants: only these variants
(a plain launch skips `manual_variants`: Exp 5's steps 150 and 200 start by hand after reading the step before). --dry-run: one line per job, its lane and slot and
the exact run_round.py command; nothing starts. Each run's folder gets the effective config (run_round.py --set); the log of the
call is <experiment folder>/logs/status.log. A run with DONE is skipped. Refuses to start (exit 1) when bin/COMMIT is not the current
source's pin, runs/ holds runs of another pin, or another call streams (machine lock); exits 1 when a job failed or a planned run has no DONE.
--own-pin: the source has moved past bin/COMMIT on purpose (a later change this folder's runs must not get: the rest of a sweep whose
first paths ran on that pin): streams the folder's pinned binaries all the same; runs/ of another pin still refuse.
"""
import argparse
import copy
import fcntl
import fnmatch
import itertools
import json
import os
import re
import shlex
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from methods import CLIENT_RANKED, METHODS  # noqa: E402
from run_round import run_dir  # noqa: E402

G = Path(__file__).resolve().parents[1]
JOB_KEYS = ('scenes', 'systems', 'viewers', 'paths', 'first_path', 'sanity_paths', 'caps_mbps', 'net_trace', 'trace_set', 'job_per_path', 'alone',
            'gpus', 'checks', 'check_jobs', 'scored_viewers')


def subst(obj, ctx):
    """obj with every '{name}' that ctx has replaced; a string that is only '{name}' becomes the value itself (an int stays an int)."""
    if isinstance(obj, str):
        m = re.fullmatch(r'\{(\w+)\}', obj)
        return ctx[m[1]] if m and m[1] in ctx else re.sub(r'\{(\w+)\}', lambda x: str(ctx.get(x[1], x[0])), obj)
    if isinstance(obj, dict):
        return {k: subst(v, ctx) for k, v in obj.items()}
    if isinstance(obj, list):
        return [subst(v, ctx) for v in obj]
    return obj


def expand_variants(specs):
    """The variant list: a spec with `vary: {key: [values]}` is one variant per combination (first key outermost)."""
    out = []
    for spec in specs or [{'name': ''}]:
        vary = spec.get('vary', {})
        for combo in itertools.product(*vary.values()):
            out.append(subst({k: v for k, v in spec.items() if k != 'vary'}, dict(zip(vary, combo))))
    names = [v['name'] for v in out]
    assert len(set(names)) == len(names), f'variant names repeat: {sorted(n for n in set(names) if names.count(n) > 1)}'
    return out


def flatten(d, prefix=''):
    """{'buffer': {'policy': 'lru'}} -> [('buffer.policy', 'lru')]"""
    return [kv for k, v in d.items() for kv in (flatten(v, f'{prefix}{k}.') if isinstance(v, dict) else [(f'{prefix}{k}', v)])]


def expand(exp, sanity=False, only=()):
    """-> phases (run one after another) of groups (run side by side) = {'lanes', 'slot0', 'jobs': [job]}; a job is one server:
    job['params'] (merged experiment < group < variant keys), scene, system, variant, first path, run_round.py --set list."""
    variants = expand_variants(exp.get('variants'))
    if sanity and 'sanity_variants' in exp:
        variants = [v for v in variants if v['name'] in exp['sanity_variants']]
    if only:
        variants = [v for v in variants if v['name'] in only]
        assert variants, f'no variant of {only}'
    else:  # a plain launch skips the manual ones (Exp 5's 150 and 200 viewers: started by hand after reading the step before)
        variants = [v for v in variants if v['name'] not in exp.get('manual_variants', [])]
    phases = []
    for phase in exp.get('phases', [{'groups': [{}]}]):
        groups = []
        for g in phase['groups']:
            jobs = []
            for v in (v for v in variants if not g.get('variants') or any(fnmatch.fnmatch(v['name'], pat) for pat in g['variants'])):
                p = {k: copy.deepcopy(d[k]) for d in (exp, g, v) for k in JOB_KEYS if k in d}
                if sanity:
                    p['paths'] = p['sanity_paths']
                f0 = p.get('first_path', 0)
                firsts = range(f0, f0 + p['paths']) if p.get('job_per_path') else [f0]
                assert not p.get('scored_viewers') or (p['paths'] == 1 and len(p.get('caps_mbps', [0])) == 1), 'scored_viewers: one run per job'
                for first in firsts:
                    for scene in p['scenes']:
                        for system in p['systems']:
                            jobs.append({'params': p, 'scene': scene, 'system': system, 'variant': v['name'], 'first': first,
                                         'set': [f'{k}={json.dumps(val)}' for k, val in flatten(v.get('set', {}))]})
            width = max((1 + (49 + j['params'].get('viewers', 1)) // 100 for j in jobs), default=1)  # slots a lane's viewer ports span
            groups.append({'lanes': g.get('lanes', 1), 'slot0': g.get('slot0', 0), 'jobs': jobs, 'slots': (g.get('slot0', 0), g.get('slot0', 0) + g.get('lanes', 1) - 1 + width)})
        spans = sorted(g['slots'] for g in groups)
        assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), f'groups of a phase share port slots: {spans}'
        phases.append(groups)
    if exp.get('server_ranked_alone'):  # Exp 4: a server-ranked system's replays beside nothing (todo Open bugs, 2026-11-19)
        for groups in phases:
            for g in groups:
                if any(METHODS[j['system']].internal not in CLIENT_RANKED for j in g['jobs']):
                    assert len(groups) == 1 and g['lanes'] == 1, 'server_ranked_alone: a server-ranked group is its phase\'s only group, one lane'
    return phases


def slot_of(group, k):
    return group['slot0'] + k % group['lanes']


def net_traces(spec):
    return [str(G / spec['dir'] / spec['files'].format(k=k)) for k in range(spec['count'])]


def command(job, slot, folder, config):
    p = job['params']
    runs = folder / 'runs' / job['variant']
    n = 1 if p.get('job_per_path') else p['paths']
    cmd = [sys.executable, str(folder / 'bin/py/edge/run_round.py'), str(runs), job['scene'], job['system']]
    if 'caps_mbps' in p:
        cmd += ['--caps', *map(str, p['caps_mbps'])]
    cmd += ['--first-path', str(job['first']), '--paths', str(n)]
    if p.get('viewers', 1) != 1:
        cmd += ['--viewers', str(p['viewers'])]
    cmd += ['--slot', str(slot)]
    if p.get('alone'):
        cmd.append('--alone')
    if p.get('gpus'):
        cmd += ['--gpu', *map(str, p['gpus'])]
    ts = p['trace_set']
    cmd += ['--bin', str(folder / 'bin'), '--config', str(config), '--trace-set', ts.get(job['scene'], ts['default'])]
    if 'net_trace' in p:
        cmd += ['--net-trace', *net_traces(p['net_trace'])]
    if job['variant']:
        cmd += ['--variant', job['variant']]
    for s in job['set']:
        cmd += ['--set', s]
    return cmd


def run_dirs(job, folder):
    p = job['params']
    n = 1 if p.get('job_per_path') else p['paths']
    scene_dir = folder / 'runs' / job['variant'] / job['scene']
    return [run_dir(scene_dir, job['system'], c, 'net_trace' in p, p.get('viewers', 1), q)
            for c in p.get('caps_mbps', [0]) for q in range(job['first'], job['first'] + n)]


# what a pin's runs depend on in this repo (paths from its root): not the launcher, the checks it runs from the source tree
# after a run, the tests, docs or results
PIN_PATHS = ('apps', 'libs', 'vendor', 'Cargo.toml', 'Cargo.lock', 'testbed/edge', 'testbed/shaper', 'testbed/config', 'testbed/third_party',
             ':(exclude)testbed/edge/run_experiment.py', ':(exclude)testbed/edge/check_priority.py',
             ':(exclude)testbed/edge/server_egress.py', ':(exclude)testbed/edge/test_*.py')
REPO = G.parent


def current_commits():
    """What edge/pin_binaries.sh writes to bin/COMMIT now: the repo's commit, -dirty if PIN_PATHS differ from it."""
    def git(*a):
        return subprocess.run(['git', '-C', str(REPO), *a], capture_output=True, text=True)
    c = git('describe', '--always').stdout.strip()
    return f'{REPO.name} {c}' + ('-dirty' if git('diff', '--quiet', 'HEAD', '--', *PIN_PATHS).returncode else '')


def same_pin(a, b):
    """Do two bin/COMMIT texts name one pin? Equal, or their commits differ only outside PIN_PATHS
    (a commit of docs, results, the launcher or a check between a sweep's sanity check and its rest)."""
    if a == b:
        return True
    ca, cb = a.split()[-1], b.split()[-1]
    return bool(a.split()[0] == b.split()[0] and 'dirty' not in ca + cb
                and subprocess.run(['git', '-C', str(REPO), 'diff', '--quiet', ca, cb, '--', *PIN_PATHS], capture_output=True).returncode == 0)


def refuse_stale(folder, own_pin=False):
    """Exit with a message when bin/ is not the current source's pin (unless own_pin: the folder goes on with its pinned
    binaries), or runs/ holds runs of another pin (a restream goes into an empty experiment folder: round 1's runs/ bin/ data/
    plots/ logs/ are archived first)."""
    commit = folder / 'bin' / 'COMMIT'
    now = current_commits()
    pinned = commit.read_text().replace('\n', ' ').strip() if commit.exists() else None
    if own_pin and pinned is None:
        sys.exit(f'{commit}: --own-pin needs a pinned folder')
    if pinned is not None and not own_pin and not same_pin(pinned, now):
        sys.exit(f'{commit}: pinned {pinned!r}, the source is now {now!r}: archive bin/ (and runs/ of that pin) and pin again')
    for root, dirs, files in os.walk(folder / 'runs'):
        if 'run.json' in files:
            got = json.loads((Path(root) / 'run.json').read_text()).get('binaries_commit', '').strip()
            if not same_pin(got, pinned or now):
                sys.exit(f'{root}: run of binaries {got!r}, this launch runs {(pinned or now)!r}: archive the old runs/ first')
        dirs[:] = [d for d in dirs if d != 'scored' and not d.startswith(('server', 'viewer'))] if 'run.json' not in files else []


class Experiment:
    def __init__(self, target, sanity=False, only=(), own_pin=False):
        self.own_pin = own_pin
        target = Path(target).resolve()
        self.config = target / 'scripts' / 'config.yaml' if target.is_dir() else target
        self.folder = self.config.parent.parent
        self.exp = yaml.safe_load(self.config.read_text())['experiment']
        self.phases = expand(self.exp, sanity, only)
        self.tag = ('sanity ' if sanity else '') + (f'variants {list(only)} ' if only else '')
        self.log_file = self.folder / 'logs' / 'status.log'
        self.lock = threading.Lock()
        self.failed = []

    def log(self, msg):
        line = f"{datetime.now(timezone.utc):%FT%TZ} {msg} | load {' '.join(Path('/proc/loadavg').read_text().split()[:3])}\n"
        with self.lock, open(self.log_file, 'a') as f:
            f.write(line)

    def fail(self, job):
        with self.lock:
            self.failed.append(self.label(job))

    def label(self, job):
        p = job['params']
        return ' '.join(x for x in (job['variant'], job['scene'], job['system'], f"path{job['first']}" if p.get('job_per_path') else '') if x)

    def dry_run(self):
        for i, groups in enumerate(self.phases):
            for j, g in enumerate(groups):
                for k, job in enumerate(g['jobs']):
                    slot = slot_of(g, k)
                    print(f'phase {i} group {j} lane {k % g["lanes"]} slot {slot} | {shlex.join(command(job, slot, self.folder, self.config))}')

    def check(self, job):
        """After a job: each finished run's checks (egress.json, priority check -> PASSED), then Exp 5's scored folder."""
        p = job['params']
        env = os.environ | {'OMP_NUM_THREADS': '2'}
        for r in run_dirs(job, self.folder):
            if not (r / 'DONE').exists() or (r / 'PASSED').exists():
                continue
            if 'egress' in p.get('checks', []):
                with open(r / 'egress.log', 'w') as out:
                    subprocess.run([sys.executable, str(G / 'edge/server_egress.py'), str(r)], stdout=out, stderr=subprocess.STDOUT)
            if 'priority' in p.get('checks', []):
                with open(r / 'priority.log', 'w') as out:
                    ok = subprocess.run(['nice', '-n', '19', sys.executable, str(G / 'edge/check_priority.py'), '--jobs', str(p.get('check_jobs', 1)), str(r)], env=env,
                                        stdout=out, stderr=subprocess.STDOUT).returncode == 0
                if ok:
                    (r / 'PASSED').touch()
                else:
                    last = (r / 'priority.log').read_text().splitlines()[-1:] or ['']
                    self.log(f"priority FAILED {r.relative_to(self.folder / 'runs')} ({last[0].split(' ', 1)[-1][:120]})")
        if p.get('scored_viewers'):
            (r,) = run_dirs(job, self.folder)
            m = self.folder / 'runs' / 'scored' / job['variant'] / r.relative_to(self.folder / 'runs' / job['variant'])
            if (r / 'DONE').exists() and not (m / 'DONE').exists():
                m.mkdir(parents=True, exist_ok=True)
                for f in ['run.json', 'config.yaml', 'server'] + [f'viewer_{u}' for u in range(p['scored_viewers'])]:
                    if (m / f).is_symlink():
                        (m / f).unlink()
                    (m / f).symlink_to(r / f)  # a real file or folder there: FileExistsError, the job is reported
                (m / 'DONE').touch()

    def lane(self, slot, lane, lanes, jobs):
        for job in jobs[lane::lanes]:
            try:
                with open(self.folder / 'logs' / f"stream_{self.label(job).replace(' ', '_').replace('/', '_')}.log", 'a') as out:
                    rc = subprocess.run(command(job, slot, self.folder, self.config), stdout=out, stderr=subprocess.STDOUT).returncode
                self.log(f'stream {self.label(job)} exit {rc}')
                if rc:
                    self.fail(job)
                self.check(job)
            except Exception as e:  # the lane goes on with its next job; the call exits 1 at the end
                self.log(f'lane {lane} job {self.label(job)} EXCEPTION {type(e).__name__}: {e}')
                self.fail(job)

    def run(self):
        (self.folder / 'logs').mkdir(exist_ok=True)
        # one streaming experiment per machine: every experiment starts at port slot 0
        lock = open(f'/tmp/gsmoqt_run_experiment_{os.getuid()}.lock', 'w')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit('another run_experiment.py is streaming on this machine (its lock /tmp/gsmoqt_run_experiment_<uid>.lock): wait for it')
        refuse_stale(self.folder, self.own_pin)
        if not (self.folder / 'bin' / 'COMMIT').exists():
            with open(self.folder / 'logs/pin.log', 'w') as out:
                pinned = subprocess.run(['bash', str(G / 'edge/pin_binaries.sh'), str(self.folder)], stdout=out, stderr=subprocess.STDOUT).returncode == 0
            if not pinned:
                self.log('pin failed')
                sys.exit(1)
        jobs = [j for groups in self.phases for g in groups for j in g['jobs']]
        self.log(f"start {self.tag}jobs {len(jobs)} config {self.config.name} binaries {(self.folder / 'bin/COMMIT').read_text().replace(chr(10), ' ')}")
        for groups in self.phases:
            threads = [threading.Thread(target=self.lane, args=(slot_of(g, k), k, g['lanes'], g['jobs'])) for g in groups for k in range(g['lanes'])]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        runs = [r for j in jobs for r in run_dirs(j, self.folder)]
        done, missing = sum((r / 'DONE').exists() for r in runs), sum(not (r / 'DONE').exists() for r in runs)
        self.log(f"streaming done: {done} of {len(runs)} runs, {sum((r / 'PASSED').exists() for r in runs)} passed, {len(self.failed)} failed jobs")
        if self.failed or missing:
            sys.exit(f'{len(self.failed)} failed jobs {self.failed[:5]}, {missing} planned runs without DONE: logs/status.log')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('target', nargs='?', help="experiment folder (its scripts/config.yaml) or a config file (the folder is the file's parent's parent)")
    ap.add_argument('--commit', action='store_true', help='print what bin/COMMIT of a pin made now says (edge/pin_binaries.sh), and exit')
    ap.add_argument('--sanity', action='store_true')
    ap.add_argument('--variants', nargs='+', default=[])
    ap.add_argument('--own-pin', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    if a.commit:
        return print(current_commits())
    e = Experiment(a.target, a.sanity, a.variants, a.own_pin)
    e.dry_run() if a.dry_run else e.run()


if __name__ == '__main__':
    main()
