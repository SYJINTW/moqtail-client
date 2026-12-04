"""Rows a server-ranked viewer (`client -c server-ranked --buffer-mb`) kept, from its logs (numpy only).
arrivals.bin: per batch t_us u64, count u32, count x u32 flat positions (every row that arrived).
dropped.bin: batch u64 (the batch's record index in arrivals.bin), count u32, count x u32: the rows of that batch the client
dropped (a tile it had evicted, in a batch the server planned before it read the eviction report); only batches that
dropped any.
"""
from pathlib import Path

import numpy as np


def _records(path: Path):
    b = path.read_bytes()
    i, out = 0, []
    while i + 12 <= len(b):
        n = int.from_bytes(b[i + 8:i + 12], 'little')
        out.append((int.from_bytes(b[i:i + 8], 'little'), np.frombuffer(b, '<u4', n, i + 12)))
        i += 12 + 4 * n
    return out


def kept_rows(ud: Path):
    """(arrival time in s, flat position) of every row the client kept, in file order: batches are written after the buffer's
    lock is released, so the file order can differ from the time order by a few batches."""
    dropped = dict(_records(ud / 'dropped.bin')) if (ud / 'dropped.bin').exists() else {}
    recs = _records(ud / 'arrivals.bin')
    if not recs:
        return np.zeros(0), np.zeros(0, np.int64)
    n = [len(p) for _, p in recs]
    ts = np.repeat(np.array([t / 1e6 for t, _ in recs]), n)
    ps = np.concatenate([p for _, p in recs]).astype(np.int64)
    if dropped:  # flags set and cleared per batch, no sort: np.isin per batch cost 0.9 s of a Campus viewer's 1.7 s (8,390 batches)
        keep = np.ones(len(ps), bool)
        flag = np.zeros(int(ps.max()) + 1, bool)
        start = np.concatenate([[0], np.cumsum(n)])
        for k, d in dropped.items():
            if k < len(recs):
                d = d[d < len(flag)]
                flag[d] = True
                keep[start[k]:start[k + 1]] = ~flag[ps[start[k]:start[k + 1]]]
                flag[d] = False
        ts, ps = ts[keep], ps[keep]
    return ts, ps


def next_eviction(rows_t, rows_tile, ev_t, ev_tile):
    """Per row, the time of the first eviction of its tile after the row arrived (inf: never evicted)."""
    scale = 1e5  # seconds: a run is shorter
    ev_key = ev_tile * scale + ev_t
    o = np.argsort(ev_key)
    ev_key, ev_tile, ev_t = ev_key[o], ev_tile[o], ev_t[o]
    j = np.searchsorted(ev_key, rows_tile * scale + rows_t, side='right')
    j_c = np.minimum(j, max(len(ev_key) - 1, 0))
    ok = (j < len(ev_key)) & (ev_tile[j_c] == rows_tile) if len(ev_key) else np.zeros(len(rows_t), bool)
    return np.where(ok, ev_t[j_c] if len(ev_key) else 0.0, np.inf)
