"""A 3DGS PLY (binary little endian, every property float32) read without loading the whole file."""
from pathlib import Path

import numpy as np


def ply_header(path: Path):
    """Property names, row count and the byte offset of the first row."""
    with path.open('rb') as f:
        names, n = [], None
        while True:
            line = f.readline().decode('ascii').strip()
            if line.startswith('element vertex'):
                n = int(line.split()[-1])
            elif line.startswith('property'):
                t, name = line.split()[1:3]
                assert t == 'float', line
                names.append(name)
            elif line == 'end_header':
                return names, n, f.tell()


def ply_columns(path, names, rows=None, block_rows=1 << 20):
    """The named properties as float32 arrays, rows `rows` in that order (default all), read in blocks of rows: a full
    load holds every property (Campus: 59 x 56.4 M floats, 13.3 GB), the Gaussian selector needs 11 of them (2.5 GB).
    Not a memory map: a column touches every page of the file, and the mapped pages count as the process's memory."""
    all_names, n, off = ply_header(Path(path))
    idx = [all_names.index(k) for k in names]
    cols = [np.empty(n, np.float32) for _ in names]
    with open(path, 'rb') as f:
        f.seek(off)
        for i in range(0, n, block_rows):
            m = min(block_rows, n - i)
            block = np.fromfile(f, np.float32, m * len(all_names)).reshape(m, len(all_names))
            for c, j in zip(cols, idx):
                c[i:i + m] = block[:, j]
    out = {}
    for k in names:  # one column gathered at a time, so the copy of all 11 is never held twice
        c = cols.pop(0)
        out[k] = c if rows is None else c[rows]
    return out
