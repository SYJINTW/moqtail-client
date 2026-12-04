"""python3 edge/test_jobs.py: a GPU with any compute process on it is refused (edge/gpu_free.py); the waiter returns at the
first unit that stops, whichever position it has in the list, and reads its result (edge/wait_units.py)."""
import json
import sys
import gpu_free
import wait_units


def test_gpu_with_a_process_is_refused():
    smi = {'--query-gpu=index,uuid': ['0, GPU-a', '1, GPU-b'],
           '--query-compute-apps=pid,gpu_uuid,used_memory': ['111, GPU-b, 9000']}
    gpu_free.smi = lambda q: smi[q]
    gpu_free.owner_and_command = lambda pid: ('someone', 'python train.py')
    assert gpu_free.users_of(0) == []
    assert gpu_free.users_of(1) == [(111, 'someone', 'python train.py', 9000)]


def test_waiter_returns_at_the_first_unit_that_stops_wherever_it_is_listed():
    states = {'a': ['active'] * 5, 'b': ['active', 'failed'], 'c': ['active'] * 5}
    wait_units.state = lambda u: states[u].pop(0) if len(states[u]) > 1 else states[u][0]
    assert wait_units.wait(['a', 'b', 'c'], poll=0) == ('b', ['a', 'c'])


def test_waiter_reads_a_successful_unit_systemd_unloaded_and_a_log_that_is_not_utf8():
    """A transient unit that ended successfully is unloaded at once: the waiter said 'not found' and exited 1 for every
    successful job; a progress bar cut mid-character in the journal crashed it with UnicodeDecodeError (2026-11-27)."""
    rec = lambda i, t, **k: json.dumps({'MESSAGE_ID': i, '__REALTIME_TIMESTAMP': str(t * 10**6), **k})  # noqa: E731
    journal = {'ok': [rec(wait_units.STARTED, 100)], 'bad': [rec(wait_units.STARTED, 100), rec(wait_units.FAILED, 200, UNIT_RESULT='exit-code')],
               'never': []}
    wait_units.run = lambda cmd: ('not-found' if cmd[0] == 'systemctl' else '\n'.join(journal[cmd[3]]))
    assert wait_units.result('ok') == 'success (journal: started, no failure since 1970-01-01 08:01 GMT+8)'
    assert wait_units.result('bad').startswith('exit-code (')
    assert wait_units.result('never') == 'not found'
    import importlib
    assert importlib.reload(wait_units).run([sys.executable, '-c', 'import sys; sys.stdout.buffer.write(b"bar \\xe2\\x96 cut")']).startswith('bar ')


if __name__ == '__main__':
    test_gpu_with_a_process_is_refused()
    test_waiter_returns_at_the_first_unit_that_stops_wherever_it_is_listed()
    test_waiter_reads_a_successful_unit_systemd_unloaded_and_a_log_that_is_not_utf8()
    print('ok')
