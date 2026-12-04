"""python edge/test_run_experiment.py: a variant's overrides reach the effective config and the client's flags; variants expand with typed
values; a server-ranked system beside another group, overlapping slots, a stale pin, runs of another pin, a second launch and a failed job
(exit code 1, a lane that raises goes on) are all refused or reported; a manual variant needs --variants; first_path moves a
job's paths and its sanity paths."""
import json
import subprocess
import tempfile
from pathlib import Path

import run_experiment as rx
import yaml
from methods import METHODS
from run_experiment import command, expand
from run_round import Run, apply_overrides, effective_config, effective_yaml, method_own, parse, server_dir_name

EXP = {'scenes': ['campus'], 'systems': ['single_order'], 'paths': 1, 'sanity_paths': 1, 'trace_set': {'default': 'spline100_90s'},
       'caps_mbps': [120], 'variants': [{'name': 'quality-{score}_{mb}mb', 'vary': {'mb': [500, 1000], 'score': ['max', 'mean-held']},
                                         'set': {'buffer': {'enabled': True, 'policy': 'quality', 'limit_mb': '{mb}', 'quality_score': '{score}'}}},
                                        {'name': 'off', 'set': {'buffer': {'enabled': False, 'policy': 'off', 'limit_mb': 0}}}]}
BASE = {'buffer': {'enabled': False, 'limit_mb': 1000, 'policy': 'visibility', 'quality_score': 'max', 'true_future_poses': False},
        'client': {'priority_loop_ms': 200}, 'viewport': {'client_horizon_s': 1.0}, 'experiment': EXP}

(groups,) = expand(EXP)
jobs = groups[0]['jobs']
assert [j['variant'] for j in jobs] == ['quality-max_500mb', 'quality-mean-held_500mb', 'quality-max_1000mb', 'quality-mean-held_1000mb', 'off'], jobs

# first_path: a later folder's jobs play paths 5..14, their sanity check paths 5..6, and run_round.py is told so
later = {**EXP, 'first_path': 5, 'paths': 10, 'sanity_paths': 2, 'variants': EXP['variants'][1:]}
for sanity, n in ((False, 10), (True, 2)):
    (job,) = expand(later, sanity=sanity)[0][0]['jobs']
    assert [d.name for d in rx.run_dirs(job, Path('/x'))] == [f'path{q}' for q in range(5, 5 + n)], rx.run_dirs(job, Path('/x'))
    a = parse(command(job, 0, Path('/x'), Path('/x/c.yaml'))[2:])
    assert (a.first_path, a.paths) == (5, n), (a.first_path, a.paths)

with tempfile.TemporaryDirectory() as d:
    cfg = Path(d) / 'config.yaml'
    cfg.write_text(yaml.safe_dump(BASE))
    job = jobs[3]
    a = parse(command(job, 0, Path(d), cfg)[2:])  # run_round.py's own parser reads the printed command
    eff = effective_config(a.config, a.set)
    assert eff['ml_tile_model']['variant'] == '', eff['ml_tile_model']  # a config without the key: the scene's own model
    assert eff['buffer'] == {'enabled': True, 'limit_mb': 1000, 'policy': 'quality', 'unit': 'track', 'quality_score': 'mean-held', 'quality_view_test': True, 'true_future_poses': False}, eff['buffer']
    assert eff['experiment'] == EXP and eff['client'] == BASE['client']  # the experiment section stays; other keys unchanged
    assert yaml.safe_load(effective_yaml(a, eff)) == eff  # what run_round.py writes into the run folder
    own = apply_overrides(effective_config(cfg, []), ['buffer.policy="own"', 'ml_tile_model.variant="own"'])  # own: the method's (edge/methods.py)
    buf, variant = method_own(own, METHODS['single_order'])  # ours as settled 2026-12-03: per MoQ object, no out-of-view-first step, the model without the box test
    assert (buf['policy'], buf['unit'], buf['quality_score'], variant) == ('quality', 'object', 'mean-held', 'view_margins'), (buf, variant)
    assert method_own(own, METHODS['vcuts_client']) == (own['buffer'] | {'policy': 'none'}, ''), method_own(own, METHODS['vcuts_client'])  # a baseline: no eviction, its own model
    assert method_own(eff, METHODS['single_order']) == (eff['buffer'], ''), 'a config that names its policy and model keeps them'
    off = effective_config(cfg, parse(command(jobs[4], 0, Path(d), cfg)[2:]).set)
    assert off['buffer']['policy'] == 'off' and off['buffer']['enabled'] is False, off['buffer']  # a quoted off stays a string
    run = Run.__new__(Run)  # the client's argv from the effective config
    run.__dict__.update(a=parse(['x', 'campus', 'single_order', '--paths', '1']), m=METHODS['single_order'], client_ranked=True, data=Path('/d'), quality_dir=Path('/q'),
                        vp='current', bwe='known', cfg=eff, buf=eff['buffer'], loop_ms=eff['client']['priority_loop_ms'], vis_box='cell', tm_variant='')
    argv = ' '.join(run.viewer_args(0))
    assert '--buffer-mb 1000 --buffer-policy quality' in argv and '--buffer-quality-score mean-held' in argv and 'view-test' not in argv and '--loop-ms 200' in argv, argv
    assert '--buffer-unit' not in argv, argv  # the default leaves older command lines as they were
    run.buf = eff['buffer'] | {'unit': 'object'}
    assert '--buffer-unit object' in ' '.join(run.viewer_args(0))
    assert '--visibility-box' not in argv, argv  # the default leaves older command lines as they were
    run.vis_box = 'extent'
    assert '--visibility-box extent' in ' '.join(run.viewer_args(0))
    run.vis_box = 'cell'
    assert '--tile-model-variant' not in argv, argv  # the scene's own model: no flag
    run.tm_variant = 'cross_scene'
    assert '--tile-model-variant cross_scene' in ' '.join(run.viewer_args(0))
    run.tm_variant = ''
    run.buf = eff['buffer'] | {'quality_view_test': False}
    assert ' '.join(run.viewer_args(0)).endswith('--buffer-quality-view-test false'), run.viewer_args(0)
    for bad in ('buffer.limit_mbb=5', 'buffer.policy=off', 'buffer.limit_mb="1000"', 'buffer.enabled=1'):  # typo, bare off, string for a number, number for a bool
        try:
            apply_overrides(effective_config(cfg, []), [bad])
            raise SystemExit(f'{bad} was accepted')
        except (AssertionError, ValueError):
            pass
    apply_overrides(effective_config(cfg, []), ['buffer.limit_mb=1000.5'])  # int and float are interchangeable

try:
    expand({**EXP, 'server_ranked_alone': True, 'systems': ['vcuts'], 'phases': [{'groups': [{}, {'systems': ['single_order']}]}]})
    raise SystemExit('a server-ranked group beside another was accepted')
except AssertionError:
    pass
expand({**EXP, 'server_ranked_alone': True, 'systems': ['vcuts'], 'phases': [{'groups': [{'systems': ['single_order']}]}, {'groups': [{}]}]})

def refused(f, *a):
    try:
        f(*a)
    except SystemExit as e:
        assert e.code, e
        return str(e.code)
    raise AssertionError(f'{f.__name__} did not refuse')


# manual variants, scored_viewers, overlapping slots
(g,) = expand({**EXP, 'manual_variants': ['off']})
assert 'off' not in [j['variant'] for j in g[0]['jobs']] and 'off' in [j['variant'] for j in expand({**EXP, 'manual_variants': ['off']}, only=['off'])[0][0]['jobs']]
for bad in ({**EXP, 'phases': [{'groups': [{'lanes': 2}, {'lanes': 1, 'slot0': 1}]}]}, {**EXP, 'scored_viewers': 10, 'paths': 2}):
    try:
        expand(bad)
        raise SystemExit('accepted')
    except AssertionError:
        pass

with tempfile.TemporaryDirectory() as d:  # a stub run_round.py: scene b exits 1, a job of scene c raises in the driver
    f = Path(d)
    (f / 'scripts').mkdir()
    (f / 'bin/py/edge').mkdir(parents=True)
    (f / 'bin/COMMIT').write_text('src 1\n')
    (f / 'bin/py/edge/run_round.py').write_text(
        "import sys, pathlib\nr = pathlib.Path(sys.argv[1]) / sys.argv[2] / '0mbps' / sys.argv[3] / 'path0'\n"
        "if sys.argv[2] != 'b':\n    r.mkdir(parents=True, exist_ok=True); (r / 'DONE').touch()\nsys.exit(sys.argv[2] == 'b')\n")
    exp = {'scenes': ['a', 'b', 'c'], 'systems': ['single_order'], 'paths': 1, 'sanity_paths': 1, 'trace_set': {'default': 'x'}, 'checks': [],
           'phases': [{'groups': [{'lanes': 2}]}]}
    (f / 'scripts/config.yaml').write_text(yaml.safe_dump({'experiment': exp}))
    rx.current_commits = lambda: 'src 1'
    assert rx.current_commits() == (f / 'bin/COMMIT').read_text().strip()
    command = rx.command
    rx.command = lambda job, *a: 1 / 0 if job['scene'] == 'c' else command(job, *a)
    msg = refused(rx.Experiment(f).run)
    rx.command = command
    assert '2 failed jobs' in msg and '2 planned runs without DONE' in msg, msg  # the exit code carries the failures
    log = (f / 'logs/status.log').read_text()
    assert 'stream a single_order exit 0' in log and 'stream b single_order exit 1' in log and 'job c single_order EXCEPTION ZeroDivisionError' in log, log
    assert 'streaming done: 1 of 3 runs, 0 passed, 2 failed jobs' in log, log
    (f / 'runs/a/0mbps/single_order/path0/run.json').write_text(json.dumps({'binaries_commit': 'src 1 '}))
    assert '1 failed jobs' in refused(rx.Experiment(f).run)  # same pin: runs kept, a sanity call and the full call share it
    rx.current_commits = lambda: 'src 2'
    assert 'pinned' in refused(rx.Experiment(f).run)  # (a) the pin is not the source's
    assert '1 failed jobs' in refused(rx.Experiment(f, own_pin=True).run)  # ... unless the folder goes on with its own pin: it streams
    rx.current_commits = lambda: 'src 1'
    (f / 'runs/a/0mbps/single_order/path0/run.json').write_text(json.dumps({'binaries_commit': 'src 0 '}))
    assert 'archive the old runs' in refused(rx.Experiment(f).run)  # (b) a run of another pin
    assert 'archive the old runs' in refused(rx.Experiment(f, own_pin=True).run)  # with its own pin too
    (f / 'runs/a/0mbps/single_order/path0/run.json').unlink()
    # one pin across commits that leave the streaming code alone (docs, the launcher), another once it changes
    with tempfile.TemporaryDirectory() as g:
        def commit(path, text):
            (Path(g) / path).parent.mkdir(parents=True, exist_ok=True)
            (Path(g) / path).write_text(text)
            for cmd in (['add', '-A'], ['-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-qm', path], ['rev-parse', '--short', 'HEAD']):
                out = subprocess.run(['git', '-C', g, *cmd], capture_output=True, text=True).stdout.strip()
            return out
        subprocess.run(['git', 'init', '-q', g])
        c = [commit('testbed/edge/run_round.py', '1'), commit('docs.md', 'x'), commit('testbed/edge/run_experiment.py', 'x'), commit('apps/relay/x.rs', '2')]
        real, rx.REPO = rx.REPO, Path(g)
        name = Path(g).name
        assert rx.same_pin(f'{name} {c[0]}', f'{name} {c[2]}') and not rx.same_pin(f'{name} {c[0]}', f'{name} {c[3]}')
        assert not rx.same_pin(f'{name} {c[0]}', f'{name} {c[1]}-dirty')
        assert not rx.same_pin(f'{name} {c[0]}', f'{name} 0000000')
        rx.REPO = real
    held = open(f'/tmp/gsmoqt_run_experiment_{rx.os.getuid()}.lock', 'w')
    rx.fcntl.flock(held, rx.fcntl.LOCK_EX)
    assert 'another run_experiment' in refused(rx.Experiment(f).run)  # a second launch at once
from datetime import datetime  # noqa: E402
t = datetime(2026, 11, 20, 1, 57, 3)  # two jobs of one scene and system in the same second, paths 0-1 and 2-3
assert server_dir_name(parse(['x', 'campus', 'single_order', '--paths', '2']), t) != \
    server_dir_name(parse(['x', 'campus', 'single_order', '--paths', '2', '--first-path', '2']), t)
import importlib.util, shutil, tempfile  # noqa: E401,E402
with tempfile.TemporaryDirectory() as d:  # a pinned copy (edge/pin_binaries.sh): bin/py/edge/methods.py, bin/py/data -> testbed/data
    (Path(d) / 'edge').mkdir()
    shutil.copy(Path(__file__).resolve().parent / 'methods.py', Path(d) / 'edge' / 'methods.py')
    (Path(d) / 'data').symlink_to(Path(__file__).resolve().parents[1] / 'data')
    spec = importlib.util.spec_from_file_location('pinned_methods', Path(d) / 'edge' / 'methods.py')
    pm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pm)
    assert pm.DATA.parent == Path(d).resolve(), pm.DATA  # G is the pinned bin/py (not the link's target), so the relay starts in bin/, which holds its certificate
print('ok')
