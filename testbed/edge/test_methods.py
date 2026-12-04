"""python3 edge/test_methods.py: recorded runs keep the internal method name of their day (run.json method), so a renamed
method must still count as client-ranked wherever a run is read (2026-11-26: after the pushpull -> axis6 rename the scorer
took every VCUTS (Client) run, the paper's and Exp 4's, for server-ranked and failed on a log those runs do not write)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from methods import CLIENT_RANKED, METHODS, client_ranked, internal  # noqa: E402


def test_recorded_names_are_read_under_their_current_name():
    assert internal('pushpull') == METHODS['vcuts_client'].internal == 'axis6'
    assert client_ranked('pushpull') and client_ranked('axis6') and not client_ranked('tile_partial')
    assert all(client_ranked(n) for n in CLIENT_RANKED)


if __name__ == '__main__':
    test_recorded_names_are_read_under_their_current_name()
    print('ok')
