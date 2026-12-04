"""Response time of a run (paper Metrics): from a request for a track (a row of subscribes.csv: a client-ranked viewer's FETCH of a tile
track, a server-ranked viewer's SUBSCRIBE; "SUBSCRIBE" below stands for either) to the first MoQ object of m = 1024 Gaussians (one object,
`transport.gaussians_per_object`) received, decoded and rendered.

  python edge/response_time.py decode <dataset dir> <out.json> [--n 300]     (gscodec env: spz bindings)
      median SPZ decode time of one object, over --n objects spread over the dataset's .spzo files
  python edge/response_time.py run <run_dir> --decode-ms <ms or decode.json>  (any env with pandas)
      writes <run_dir>/response.csv (one row per SUBSCRIBE), viewport.csv (one row per tile entering the view) and
      response_summary.csv (one row per viewer)

response_ms = (first object on the track - SUBSCRIBE sent) + decode_ms + wait for the viewer's next frame + render_ms.
  - SUBSCRIBE send time: viewer_<u>/subscribes.csv (client written, same clock as arrivals.csv; a run without it gets no
    startup response).
  - first object: earliest arrivals.csv row of the track (`track_alias`; the single-track viewer of peer-to-peer / VCUTS
    has no alias column: every row is that track). Whole-tile delivery (LTS-like) shows a tile only once complete, so
    there "first object" is the object that completes the tile, here and in the viewport-change response.
  - decode_ms: measured offline once per scene (`decode`), the same for every object (SPZ codes 1024 Gaussians per object).
  - frame wait: frames are due every 1/15 s (trace_path); the object is shown at the next frame time after decoding.
  - render_ms: GPU time (quality.csv `render_ms`) of rendering only the Gaussians held at that pose that are visible, at
    the first scored pose at or after that frame time with something held (poses are scored every 8th frame). It is
    measured on the scoring GPU, not on a client device, and grows with what is held.
Two numbers per viewer, comparable across methods (response_summary.csv):
  - startup response = first SUBSCRIBE sent -> first frame showing any object (min over the viewer's SUBSCRIBEs).
  - viewport-change response (viewport.csv): a tile enters the view at frame f (in view at f, out of view for the 15
    frames before) and nothing of it was received before f -> first object (client-ranked methods, track // n_layers = tile)
    or first Gaussian (peer-to-peer, VCUTS: flat position -> tile by the catalog's index_offsets) of that tile received,
    + decode + frame wait + render, counted from frame f. Tiles that already hold something at f are not events (nothing
    to wait for); events never answered are counted in n_viewport_unanswered. MoQSplat has no tiles (two groups spanning
    the scene, never out of view): no viewport-change response.
response.csv keeps one row per SUBSCRIBE as raw data: it mixes startup with queueing that a priority asks for (a
low-priority tile waits on purpose), so it is not a cross-method number.
"""
import argparse
import json
import math
import sys
import time
import yaml
from pathlib import Path

FPS = 15.0


def decode_ms(dataset: Path, n: int) -> dict:
    G = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(G / 'data'))
    import spz_codec
    files = sorted(dataset.glob('tile_*/*.spzo'))
    assert files, f'no .spzo files in {dataset}'
    blobs = []
    step = max(1, len(files) // n)
    for f in files[::step][:n]:
        b = f.read_bytes()
        assert b[:4] == b'SPZO'
        k = int.from_bytes(b[4:8], 'little')
        sizes = [int.from_bytes(b[8 + 4 * i:12 + 4 * i], 'little') for i in range(k)]
        pos = 8 + 4 * k
        blobs.append(b[pos:pos + sizes[0]])  # the first object of the file: 1024 Gaussians
    ts = sorted(spz_codec.decode(b)[1] * 1e3 for b in blobs)
    return {'dataset': str(dataset), 'objects': len(ts), 'median_ms': ts[len(ts) // 2], 'p90_ms': ts[int(len(ts) * 0.9)]}


def shown_after(t_first: float, dec_ms: float, q):
    """(frame wait ms, render ms) for an object received at t_first: shown at the next frame after decoding, rendered at
    the first scored pose from then on that holds something (q: that viewer's quality.csv rows, sorted by t_s)."""
    t_ready = t_first + dec_ms / 1e3
    t_frame = math.ceil(t_ready * FPS - 1e-9) / FPS
    later = q[q.t_s >= t_frame]
    rend = float((later if len(later) else q).iloc[0].render_ms) if len(q) else float('nan')
    return (t_frame - t_ready) * 1e3, rend


def tile_view(cj: dict, trace_path: Path, vis_box: str = 'cell'):
    """(boxes in view per frame: (n_frames, n_tiles) bool, flat-position tile offsets or None) or None without tile boxes.
    vis_box: the run's visibility.box (extent: the boxes the run's in-view tests used)."""
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if vis_box == 'extent':
        mn, mx = np.array(cj['tile_min_extent']), np.array(cj['tile_max_extent'])
    elif 'tile_min_corners' in cj:
        mn, mx = np.array(cj['tile_min_corners']), np.array(cj['tile_max_corners'])
    elif 'tiling_cache' in cj:
        z = np.load(cj['tiling_cache'])
        mn, mx = z['min_corners'], z['max_corners']
    else:
        return None
    import torch
    from eval_quality import CFG, load_camera_from_streaming_config
    from visibility import tiles_in_view
    tr = json.loads(trace_path.read_text())
    W, H = CFG['render']['width'], CFG['render']['height']
    mn_t, mx_t = torch.tensor(mn), torch.tensor(mx)
    return np.stack([tiles_in_view(mn_t, mx_t, load_camera_from_streaming_config(dict(f, camera_angle_x=tr['camera_angle_x']), width=W, height=H),
                                   device='cpu').numpy() for f in tr['frames']])


def shown_per_alias(ud: Path, ar, cj: dict):
    """Per track alias, the arrival time from which the viewer can show the track: its first object, or with whole-tile
    delivery (LTS-like) the object that completes the tile (nan: never complete)."""
    import pandas as pd
    from eval_quality import whole_tile
    if not whole_tile(json.loads((ud.parent / 'run.json').read_text()), ud):
        return ar.groupby('track_alias').t_s.min()
    tr = pd.read_csv(ud / 'tracks.csv')
    off = cj['index_offsets']
    need = {a: off[t + 1] - off[t] for a, t in zip(tr.track_alias, tr.track)}
    g = ar.groupby('track_alias').agg(t=('t_s', 'max'), rows=('rows', 'sum'))
    return pd.Series({a: (r.t if r.rows >= need[a] else math.nan) for a, r in g.iterrows()})


def first_per_tile(ud: Path, cj: dict, n_tiles: int):
    """Time of the first object / Gaussian of each tile received (nan: never), or None for a method without tiles."""
    import numpy as np
    import pandas as pd
    first = np.full(n_tiles, np.nan)
    if (ud / 'arrivals.bin').exists():  # peer-to-peer, VCUTS: flat positions in arrival order
        from eval_quality import read_arrivals
        times, cum, pos = read_arrivals(ud / 'arrivals.bin')
        t_of_pos = times[np.searchsorted(cum, np.arange(len(pos)), side='right')]
        tile = np.searchsorted(np.array(cj['index_offsets']), pos, side='right') - 1
        for k in range(n_tiles):
            tk = t_of_pos[tile == k]
            if len(tk):
                first[k] = tk.min()
        return first
    tr = pd.read_csv(ud / 'tracks.csv')
    ar = pd.read_csv(ud / 'arrivals.csv')
    track = dict(zip(tr.track_alias, tr.track))
    shown = shown_per_alias(ud, ar[ar.track_alias.isin(track)], cj)
    for k, t in shown.groupby([int(track[a]) // cj['n_layers'] for a in shown.index]).min().items():
        first[k] = t
    return first


def response(run: Path, dec_ms: float) -> None:
    import numpy as np
    import pandas as pd
    rj = json.loads((run / 'run.json').read_text())
    cj = json.loads(Path(rj['catalog']).read_text())
    rows, summ, vrows = [], [], []
    for ud in sorted(run.glob('viewer_*'), key=lambda d: int(d.name.split('_')[1])):
        u = int(ud.name.split('_')[1])
        q = pd.read_csv(run / 'quality.csv')
        q = q[(q.user == u) & (q.n_gaussians > 0) & (q.render_ms > 0)].sort_values('t_s')
        row = dict(user=u)
        if (ud / 'subscribes.csv').exists():
            sb = pd.read_csv(ud / 'subscribes.csv')
            ar = pd.read_csv(ud / 'arrivals.csv')
            first = shown_per_alias(ud, ar, cj) if 'track_alias' in ar else {0: ar.t_s.min()}
            out = []
            for r in sb.itertuples():
                tf = first.get(r.track_alias)
                if tf is None or tf != tf:
                    continue  # never delivered
                wait, rend = shown_after(tf, dec_ms, q)
                out.append(dict(user=u, t_subscribe_s=r.t_s, track=r.track, t_first_object_s=tf, decode_ms=dec_ms,
                                frame_wait_ms=wait, render_ms=rend, response_ms=(tf - r.t_s) * 1e3 + dec_ms + wait + rend))
            rows += out
            if out:
                d = pd.DataFrame(out)
                row.update(n_subscribes=len(sb), n_answered=len(d),
                           startup_response_ms=((d.t_subscribe_s + d.response_ms / 1e3).min() - sb.t_s.min()) * 1e3)
        vb = (yaml.safe_load((run / 'config.yaml').read_text()) or {}).get('visibility', {'box': 'cell'})['box']
        vis = tile_view(cj, Path((ud / 'trace_path').read_text().strip()), vb)
        if vis is not None:
            first = first_per_tile(ud, cj, vis.shape[1])
            ev, unanswered = [], 0
            for f in range(1, len(vis)):
                for k in np.nonzero(vis[f] & ~vis[max(0, f - 15):f].any(0))[0]:
                    t_f = f / FPS
                    if first[k] == first[k] and first[k] < t_f:
                        continue  # something of the tile was already held
                    if first[k] != first[k]:
                        unanswered += 1
                        continue
                    wait, rend = shown_after(first[k], dec_ms, q)
                    ev.append(dict(user=u, tile=int(k), t_enter_s=t_f, t_first_s=first[k], frame_wait_ms=wait, render_ms=rend,
                                   response_ms=(first[k] - t_f) * 1e3 + dec_ms + wait + rend))
            vrows += ev
            v = pd.DataFrame(ev, columns=['response_ms'])
            row.update(n_viewport_events=len(ev), n_viewport_unanswered=unanswered,
                       viewport_response_median_ms=v.response_ms.median(), viewport_response_p90_ms=v.response_ms.quantile(0.9))
        summ.append(row)
    cols = ['user', 't_subscribe_s', 'track', 't_first_object_s', 'decode_ms', 'frame_wait_ms', 'render_ms', 'response_ms']
    pd.DataFrame(rows, columns=cols).to_csv(run / 'response.csv', index=False, float_format='%.3f')
    pd.DataFrame(vrows).to_csv(run / 'viewport.csv', index=False, float_format='%.3f')
    pd.DataFrame(summ).to_csv(run / 'response_summary.csv', index=False, float_format='%.3f')


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest='cmd', required=True)
    d = sp.add_parser('decode')
    d.add_argument('dataset', type=Path)
    d.add_argument('out', type=Path)
    d.add_argument('--n', type=int, default=300)
    r = sp.add_parser('run')
    r.add_argument('run', type=Path)
    r.add_argument('--decode-ms', required=True)
    a = p.parse_args()
    if a.cmd == 'decode':
        res = decode_ms(a.dataset, a.n)
        a.out.write_text(json.dumps(res, indent=1))
        print(res)
    else:
        v = a.decode_ms
        response(a.run, json.loads(Path(v).read_text())['median_ms'] if v.endswith('.json') else float(v))


if __name__ == '__main__':
    main()
