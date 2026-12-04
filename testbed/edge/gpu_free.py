"""Refuse a GPU that a process already uses: a job starts only on an empty GPU (.claude/CLAUDE.md, Shared workstation; a
scorer started beside the 4D D-NeRF rerun on GPU 0 ran it out of memory, 2026-11-26).
  python3 edge/gpu_free.py GPU      exit 0 if no compute process is on GPU (nvidia-smi index), else exit 1 naming each
                                    (pid, owner, MiB, command); launchers run it first (`... || exit 1`)
Standard library only, so any python runs it."""
import os
import pwd
import subprocess
import sys


def smi(*query):
    return subprocess.run(['nvidia-smi', *query, '--format=csv,noheader,nounits'], capture_output=True, text=True,
                          check=True).stdout.strip().splitlines()


def owner_and_command(pid: int):
    try:
        uid = int(next(l for l in open(f'/proc/{pid}/status') if l.startswith('Uid:')).split()[1])
        cmd = open(f'/proc/{pid}/cmdline', 'rb').read().replace(b'\0', b' ').decode(errors='replace').strip()
        return pwd.getpwuid(uid).pw_name, cmd[:120]
    except (OSError, StopIteration, KeyError):
        return '?', '?'


def users_of(gpu: int):
    """[(pid, owner, MiB, command)] of the compute processes on GPU `gpu`, this process excluded."""
    uuid = dict(l.split(', ') for l in smi('--query-gpu=index,uuid')).get(str(gpu))
    assert uuid, f'no GPU {gpu}'
    out = []
    for l in smi('--query-compute-apps=pid,gpu_uuid,used_memory'):
        pid, u, mib = (x.strip() for x in l.split(','))
        if u == uuid and int(pid) != os.getpid():
            out.append((int(pid), *owner_and_command(int(pid)), int(mib)))
    return out


def main():
    gpu = int(sys.argv[1])
    busy = users_of(gpu)
    for pid, user, cmd, mib in busy:
        print(f'GPU {gpu} in use: pid {pid} ({user}) {mib} MiB: {cmd}', file=sys.stderr)
    sys.exit(1 if busy else 0)


if __name__ == '__main__':
    main()
