"""Server and relay traffic of a run, from the relay's `server/conn_log.csv` (every 50 ms per connection).

  python edge/server_egress.py <run dir> [...] [--csv out.csv]     (any env with pandas)

Writes <run>/egress.json per run (unless --no-run-json) and one row per run to --csv. The window is the viewers' session: the earliest
viewer start (`client.json` t0_epoch_ms) to the latest start + run.json `session_s`.
  - server -> relay: bytes the relay received on its connections that are not on a viewer port (the server's sender or
    publisher), from the relay's `udp_rx_bytes` (UDP payload, QUIC headers
    included). A conn_log without that column (older runs) gets udp_rx_datagrams x the server's mean bytes per
    datagram (upstream payload of relay_cache_stats/cache_upstream.csv over datagrams received), marked in `source`.
  - relay -> viewers: `udp_tx_bytes` of the connections on viewer ports.
  - mean and peak 1 s rate of each, and for server-ranked runs the payload bytes the sender logged for these viewers
    (server/edge/edge_ticks_<u>.csv `bytes`, ticks inside the window).
  - server_cpu_s (per role) from <run>/server_usage.json when the run has one (edge/run_round.py).
"""
import argparse
import json
from pathlib import Path


def per_second(c, col, w0, w1):
    """Bytes per second of the window summed over connections: each connection's counter at second boundaries."""
    import numpy as np
    edges = np.arange(w0, w1 + 1, 1000)
    tot = np.zeros(len(edges))
    for _, g in c.groupby('connection'):
        i = np.searchsorted(g.epoch_ms.values, edges, side='right') - 1
        v = g[col].values
        tot += np.where(i >= 0, v[np.clip(i, 0, None)], 0)
    return np.diff(tot)


def egress(run: Path, write: bool = True) -> dict:
    import pandas as pd
    rj = json.loads((run / 'run.json').read_text())
    viewers = sorted(run.glob('viewer_*'), key=lambda d: int(d.name.split('_')[1]))
    t0 = [json.loads((v / 'client.json').read_text())['t0_epoch_ms'] for v in viewers]
    w0, w1 = min(t0), int(max(t0) + rj['session_s'] * 1e3)
    srv = run / 'server'
    c = pd.read_csv(srv / 'conn_log.csv')
    on_viewer = c.local_port.isin([int(p) for p in rj['viewer_ports'].split()])
    server, views = c[~on_viewer].copy(), c[on_viewer]
    if 'udp_rx_bytes' in c:
        source = 'udp_rx_bytes'
    else:
        last = server.groupby('connection').udp_rx_datagrams.max().sum()
        up = pd.read_csv(srv / 'relay_cache_stats/cache_upstream.csv').upstream_bytes.sum()
        server['udp_rx_bytes'] = server.udp_rx_datagrams * (up / last)
        source = f'udp_rx_datagrams x {up / last:.0f} B (estimate: no udp_rx_bytes column)'
    out = {'run': str(run), 'window_s': (w1 - w0) / 1e3, 'source': source}
    for name, d, col in (('server_to_relay', server, 'udp_rx_bytes'), ('relay_to_viewers', views, 'udp_tx_bytes')):
        s = per_second(d, col, w0, w1)
        out[f'{name}_bytes'] = float(s.sum())
        out[f'{name}_mean_mbps'] = float(s.mean() * 8 / 1e6)
        out[f'{name}_peak_1s_mbps'] = float(s.max() * 8 / 1e6)
    ticks = [srv / 'edge' / f'edge_ticks_{v.name.split("_")[1]}.csv' for v in viewers]
    if all(t.exists() for t in ticks):
        out['sender_payload_bytes'] = float(sum(
            t_.bytes[(t_.epoch_ms >= w0) & (t_.epoch_ms <= w1)].sum() for t_ in (pd.read_csv(t) for t in ticks)))
    if (run / 'server_usage.json').exists():
        u = json.loads((run / 'server_usage.json').read_text())
        out['server_cpu_s'], out['server_cpu_cores'] = u['cpu_s'], u['server_cpu_cores']
    if write:
        (run / 'egress.json').write_text(json.dumps(out, indent=1) + '\n')
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('runs', nargs='+', type=Path)
    p.add_argument('--csv', type=Path)
    p.add_argument('--no-run-json', action='store_true', help='do not write <run>/egress.json (recorded runs of an old experiment)')
    a = p.parse_args()
    rows = [egress(r, not a.no_run_json) for r in a.runs]
    if a.csv:
        import pandas as pd
        pd.DataFrame([{k: v for k, v in r.items() if k != 'server_cpu_s'} for r in rows]).to_csv(a.csv, index=False, float_format='%.3f')
    for r in rows:
        print(r['run'], {k: round(v, 2) if isinstance(v, float) else v for k, v in r.items() if k not in ('run', 'server_cpu_s')})


if __name__ == '__main__':
    main()
