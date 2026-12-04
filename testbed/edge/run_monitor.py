"""Once a second during a run: what the link took, and whether the run's processes waited for a CPU core.
Lets edge/check_limits.py tell, per viewer and second, whether the network trace, the method or the machine limited it.
  python3 edge/run_monitor.py <run dir> <server dir> <run script pid> <relay port> [...]
                               (started by edge/run_round.py; stops when killed or when the run script is gone)
Writes <run dir>/monitor/
  ports.csv  t, port, sent_bytes, overlimits, backlog_bytes, class_mbps: the rate limiter (tbf qdisc) of each shaped relay
             port (cumulative counters; overlimits grows whenever packets waited for the link's rate; backlog_bytes = its
             queue, without the packets held for the delay; class_mbps = the rate it has now, to check against what the
             trace replay says it applied)
  procs.csv  t, pid, role, cpu_ns, wait_ns: per process of the run, time on a core (utime + stime of /proc/<pid>/stat,
             exited threads included, 10 ms ticks) and time runnable but waiting for one (summed over the threads seen,
             /proc/<pid>/task/*/schedstat; per-thread increments clipped at 0, so the sum never goes down); roles: relay:<port>, edge, selector, selector_<k> (methods.py selector_role), publisher, viewer_<u>
             (viewers: --save-frame-dir under the run dir; server processes: their log dir under the server dir, the
             publisher by its relay port)
  psi.csv    t, some_us, full_us: machine-wide CPU pressure (/proc/pressure/cpu, cumulative)
"""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from methods import selector_role
from tc_stats import qdiscs

run, srv = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
script = int(sys.argv[3])
ports = {int(p) for p in sys.argv[4:]}
out = run / 'monitor'
out.mkdir(exist_ok=True)


def role(pid):
    try:
        a = [c.decode(errors='replace') for c in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0') if c]
    except OSError:
        return None
    if not a:
        return None
    exe, s = os.path.basename(a[0]), ' '.join(a)
    if exe in ('bash', 'sh', 'dash'):
        return None  # may be a child not yet exec'd into the program: look again next time
    under = lambda d: f' {d}/' in s or f'={d}/' in s  # a path argument inside that folder (not a sibling with that prefix)
    if exe == 'relay':
        m = re.search(r'--port (\d+)', s)
        return f'relay:{m.group(1)}' if m and int(m.group(1)) in ports else None
    if exe.startswith('python') and 'scheduler.py' in s and under(srv):
        m = re.search(r'--socket \S+_(\d+)\.sock', s)  # run_round.py's socket of selector k
        return selector_role(int(m.group(1))) if m else None
    if exe == 'origin-edge':
        if '-c edge' in s:
            return 'edge' if under(srv) else None
        m = re.search(r'--server \S+:(\d+)', s)
        return 'publisher' if m and int(m.group(1)) in ports else None
    if exe == 'client':
        m = re.search(r'--save-frame-dir (\S+)/(viewer_\d+)', s)
        return m.group(2) if m and Path(m.group(1)).resolve() == run else None
    return ''  # a process of something else: not looked at again


CLK_TCK = os.sysconf('SC_CLK_TCK')


class Usage:
    """Cumulative on-core and waiting time of one process. On-core from the process's own counter: a sum over the
    threads seen misses threads that live between two readings (the server's SPZ encoder threads live for one batch).
    Waiting has no process counter: threads are tracked by tid, a vanished thread keeps its last value."""

    def __init__(self):
        self.total = [0, 0]
        self.threads = None

    def read(self, pid):
        f = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        now = {}
        for t in Path(f'/proc/{pid}/task').iterdir():
            try:
                c, w, _ = (t / 'schedstat').read_text().split()
            except (OSError, ValueError):
                continue
            now[t.name] = (int(c), int(w))
        if self.threads is None:
            self.threads = now
            self.total[1] = sum(v[1] for v in now.values())
        for tid, (c, w) in now.items():
            pw = self.threads.get(tid, (0, 0))[1]  # a thread new since the last reading started at 0
            self.total[1] += max(0, w - pw)
            self.threads[tid] = (c, w)
        self.total[0] = (int(f[11]) + int(f[12])) * 1_000_000_000 // CLK_TCK
        return self.total


files = {k: open(out / f'{k}.csv', 'a', buffering=1) for k in ('ports', 'procs', 'psi')}
for k, h in (('ports', 't,port,sent_bytes,overlimits,backlog_bytes,class_mbps'), ('procs', 't,pid,role,cpu_ns,wait_ns'),
             ('psi', 't,some_us,full_us')):
    if files[k].tell() == 0:
        files[k].write(h + '\n')
roles = {}
usage = {}
while True:
    if not os.path.exists(f'/proc/{script}'):
        break
    t = time.time()
    psi = dict(re.findall(r'(some|full) .*?total=(\d+)', Path('/proc/pressure/cpu').read_text()))
    files['psi'].write(f'{t:.3f},{psi["some"]},{psi.get("full", 0)}\n')
    tc = subprocess.run(['tc', '-s', 'qdisc', 'show'], capture_output=True, text=True).stdout
    for kind, port, sent, _, over, backlog, rate in qdiscs(tc):
        if kind == 'tbf' and (port in ports or not ports):
            files['ports'].write(f'{t:.3f},{port},{sent},{over},{backlog},{rate:.3f}\n')
    for d in os.listdir('/proc'):
        if not d.isdigit():
            continue
        pid = int(d)
        if pid not in roles:  # None (no cmdline yet: read just before its exec, or gone) is asked again next second
            r = role(pid)
            if r is not None:
                roles[pid] = r
        if roles.get(pid):
            try:
                c, w = usage.setdefault(pid, Usage()).read(pid)
            except OSError:
                continue
            files['procs'].write(f'{t:.3f},{pid},{roles[pid]},{c},{w}\n')
    time.sleep(max(0.0, 1.0 - (time.time() - t)))
