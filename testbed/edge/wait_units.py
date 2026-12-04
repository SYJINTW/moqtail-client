"""The session's waiter for detached jobs: returns as soon as the first of the given systemd user units is no longer
running (ended, failed, or never started), so one waiter covers a job's start and its end, and several jobs at once
(.claude/CLAUDE.md, Doing the work; a waiter watching units one after another hid a dead unit for 3 h, 2026-11-26).
  python3 edge/wait_units.py UNIT ... [--poll 30]     (run_in_background)
Prints the unit that stopped (its result and its last log lines), the units still running, and the time in GMT+8;
exit 0 if it succeeded, 1 otherwise. Standard library only."""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone


STARTED, FAILED = '39f53479d3a045ac8e11786248231fbf', 'd9b373ed55a64feb8242e02dbe79a49c'  # systemd catalog message ids


def run(cmd):
    """A command's output; bytes that are not UTF-8 (progress bars cut mid-character in the journal) are replaced."""
    return subprocess.run(cmd, capture_output=True, text=True, errors='replace').stdout


def state(unit):
    return run(['systemctl', '--user', 'is-active', unit]).strip()


def result(unit):
    """The unit's result. systemd unloads a transient unit that ended successfully at once (a failed one stays loaded),
    so for a unit it no longer knows the journal tells: its last record of a start or a failure, with its time;
    'not found' if it never started."""
    show = lambda k: run(['systemctl', '--user', 'show', unit, '-p', k, '--value']).strip()  # noqa: E731
    if show('LoadState') != 'not-found':
        return show('Result')
    out = run(['journalctl', '--user', '-u', unit, '-o', 'json', '--output-fields=MESSAGE_ID,UNIT_RESULT', '--no-pager',
               f'MESSAGE_ID={STARTED}', '+', f'MESSAGE_ID={FAILED}'])
    last = [json.loads(l) for l in out.splitlines()][-1:]
    if not last:
        return 'not found'
    failed = last[0]['MESSAGE_ID'] == FAILED
    r = last[0].get('UNIT_RESULT', 'failed') if failed else 'success'
    return f'{r} (journal: {"failed" if failed else "started, no failure since"} {gmt8(int(last[0]["__REALTIME_TIMESTAMP"]) / 1e6)})'


def gmt8(t):
    return datetime.fromtimestamp(t, timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M GMT+8')


def last_lines(unit, n=3):
    out = run(['journalctl', '--user', '-u', unit, '-n', '20', '--no-pager', '-o', 'cat'])
    return [l[:200] for l in out.splitlines() if 'blob data' not in l][-n:]


def wait(units, poll=30):
    """The first unit that is not running, and the ones still running."""
    while True:
        for u in units:
            if state(u) not in ('active', 'activating', 'reloading'):
                return u, [v for v in units if v != u and state(v) in ('active', 'activating', 'reloading')]
        time.sleep(poll)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('units', nargs='+')
    p.add_argument('--poll', type=float, default=30)
    a = p.parse_args()
    u, running = wait(a.units, a.poll)
    r = result(u)
    print(f'{u} stopped: {r or "unknown"}')
    for l in last_lines(u):
        print(f'  {l}')
    print(f'still running: {" ".join(running) or "none"}')
    print(gmt8(time.time()))
    sys.exit(0 if r.split()[0] == 'success' else 1)


if __name__ == '__main__':
    main()
