"""python edge/test_eval_scene.py (gaussian_splatting env, a GPU): the scorer starts every process it needs (the ffmpeg
writers of every path, git for scorer.json) before it loads a scene; started after, each forked the loaded process (20 GB,
pinned) and cost about 5 s (Campus 2026-11-26: 282 of 643 s); a server-ranked viewer's kept rows without a sort per
logged batch (np.isin per batch: 0.9 s of a Campus viewer's 1.7 s)."""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import arrival_log
import eval_quality
import eval_scene

RUN = Path(__file__).resolve().parents[1] / 'data/test_fixtures/check_priority/full'  # a recorded run, 10 viewers


class Loaded(Exception):
    pass


def test_processes_start_before_the_scene_loads():
    started, at_load = [], []
    popen = subprocess.Popen

    def counting_popen(*a, **k):
        pr = popen(*a, **k)
        started.append((a[0][0], pr))
        return pr

    def load(*a, **k):
        at_load.append((len(started), eval_quality.edge_git.cache_info().currsize))
        raise Loaded

    subprocess.Popen, eval_scene.load_scene_lean = counting_popen, load
    eval_quality.edge_git.cache_clear()
    with tempfile.TemporaryDirectory() as out:
        sys.argv = ['eval_scene.py', str(RUN), '--vmaf-frames', '--out', out]
        try:
            eval_scene.main()
        except Loaded:
            pass
        finally:
            subprocess.Popen = popen
            for _, pr in started:  # the writers got no frames: stop them before their folder goes
                if pr.stdin:
                    pr.kill()
                pr.wait()
    n_paths = len({(d / 'trace_path').read_text() for d in RUN.glob('viewer_*')})
    assert at_load, 'the scorer never loaded a scene'
    n, git_cached = at_load[0]
    assert [c for c, _ in started].count('ffmpeg') == n_paths * 2 and n == len(started), (started, at_load)  # one run: a reference and a run video per path
    assert git_cached == 1


def test_kept_rows_drops_per_batch_without_a_sort_per_batch():
    """A row dropped in one batch is removed from that batch only; np.isin is never called."""
    def records(path, recs):
        path.write_bytes(b''.join(int(k).to_bytes(8, 'little') + len(p).to_bytes(4, 'little') + np.array(p, '<u4').tobytes() for k, p in recs))
    with tempfile.TemporaryDirectory() as d:
        ud = Path(d)
        records(ud / 'arrivals.bin', [(1_000_000, [5, 7, 9]), (2_000_000, [7, 3]), (3_000_000, [9])])
        records(ud / 'dropped.bin', [(0, [7]), (2, [9])])  # batch index, its dropped rows
        isin = np.isin
        np.isin = lambda *a, **k: (_ for _ in ()).throw(AssertionError('np.isin called'))
        try:
            t, pos = arrival_log.kept_rows(ud)
        finally:
            np.isin = isin
    assert pos.tolist() == [5, 9, 7, 3] and t.tolist() == [1.0, 1.0, 2.0, 2.0]


def test_an_eviction_from_an_object_ends_only_the_objects_from_it_on():
    """Track 0 (3 objects of 2 Gaussians) is held whole from 1 s; at 5 s the buffer evicts it from object 1 (evictions.csv
    from_object): object 0 stays to the end, objects 1 and 2 end at 5 s; object 1 comes again at 7 s. Track 1, evicted with
    from_object 0, ends whole."""
    with tempfile.TemporaryDirectory() as d:
        ud = Path(d)
        (ud / 'tracks.csv').write_text('track,name,track_alias,size_bytes\n0,a,10,60\n1,b,11,20\n')
        (ud / 'arrivals.csv').write_text('t_s,track_alias,object,bytes,kept\n1,10,0,20,1\n1,10,1,20,1\n1,10,2,20,1\n2,11,0,20,1\n7,10,1,20,1\n')
        (ud / 'evictions.csv').write_text('t_s,track,gaussians,objects,from_object\n5,0,4,2,1\n6,1,2,1,0\n')
        idx, t0, t1 = eval_scene.held_intervals({'method': 'client_tiles'}, ud, {'index_offsets': [0, 6, 8], 'gaussians_per_object': 2}, np.arange(8))
    got = sorted(zip(idx.tolist(), t0.tolist(), t1.tolist()))
    inf = float('inf')
    assert got == [(0, 1, inf), (1, 1, inf), (2, 1, 5), (2, 7, inf), (3, 1, 5), (3, 7, inf), (4, 1, 5), (5, 1, 5), (6, 2, 6), (7, 2, 6)], got


if __name__ == '__main__':
    test_kept_rows_drops_per_batch_without_a_sort_per_batch()
    test_an_eviction_from_an_object_ends_only_the_objects_from_it_on()
    test_processes_start_before_the_scene_loads()
    print('ok')
