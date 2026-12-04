"""Fails when the methods of a sweep did not run under the same constraints: reads every run.json under <runs dir> and
compares, per (scene, cap), the settings every method must share. Allowed differences: each method's own buffer
replacement (edge/methods.py `buffer`, config buffer.policy: own).

  python3 edge/check_same_constraints.py <runs dir>      exit 1 with one line per difference
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from methods import METHODS  # noqa: E402

SHARED = ('bw_estimator', 'viewport_predictor', 'session_s', 'server_relay_rtt_ms', 'net_loss', 'net_delay', 'queue_kb',
          'buffer_enabled', 'buffer_mb', 'payload_share', 'client_horizon_s', 'binaries_commit', 'trace_set', 'users')


def rate_source(link):  # every method's rate must come from QUIC, never from the true cap
    return 'QUIC' if link.startswith('estimated: QUIC BBR') and 'known' not in link else link


def main():
    runs = defaultdict(list)
    for f in sorted(Path(sys.argv[1]).glob('*/*/*/*/run.json')):  # <scene>/<cap>mbps or net_trace/<method>/<replay>
        r = json.loads(f.read_text())
        runs[(r['scene'], r['mbps'])].append((f.parent, r))
    bad = []
    for (scene, cap), rs in sorted(runs.items()):
        for key in SHARED + ('rate_source',):
            values = defaultdict(list)
            for d, r in rs:
                values[rate_source(r['link_knowledge']) if key == 'rate_source' else r.get(key)].append(r['paper_method'])
            if len(values) > 1:
                bad.append(f'{scene} {cap} Mbit/s {key}: ' + '; '.join(f'{v!r}: {sorted(set(m))}' for v, m in values.items()))
        for d, r in rs:
            own = METHODS[r['paper_method']].buffer
            cfg = (d / 'config.yaml').read_text()
            if r.get('buffer_enabled') and 'policy: own' in cfg and r['buffer_policy'] != own:
                bad.append(f'{d}: buffer policy {r["buffer_policy"]}, the method\'s own is {own}')
    print('\n'.join(bad) or f'same constraints: {sum(map(len, runs.values()))} runs')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
