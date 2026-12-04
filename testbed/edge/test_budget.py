"""python edge/test_budget.py (gaussian_splatting env): the selector's per-tick budget from a given link rate."""
import scheduler


def test_budget_is_rate_times_tick_times_margin():
    wire = 240
    assert scheduler.gaussian_budget(12.5e6, 0.3, 1.2, 0, wire) == int(12.5e6 * 0.3 * 1.2) // wire


def test_backlog_is_subtracted_and_never_negative():
    assert scheduler.gaussian_budget(1e6, 0.3, 1.0, 100_000, 100) == 2000
    assert scheduler.gaussian_budget(1e6, 0.3, 1.0, 10_000_000, 100) == 0


def test_known_cap_is_the_full_knowledge_rate():
    assert scheduler.link_bw(100, 0.0) == 12.5e6
    assert scheduler.link_bw(100, 99e9) == 12.5e6


def test_request_rate_is_used_as_given_with_no_ramp_and_no_fallback():
    initial = 240_000 / 0.333
    assert scheduler.link_bw(None, initial) == initial  # first tick: QUIC's initial rate from the edge
    assert scheduler.link_bw(None, initial) == initial  # same input, same budget on the next tick: nothing grows by itself
    assert scheduler.link_bw(None, 12.5e6) == 12.5e6
    assert scheduler.link_bw(None, 0.0) == 0.0  # no measured-rate fallback


def test_report_loop_bytes_are_not_a_queue():
    # 1 MB/s, 0.24 s loop: 240 kB unconfirmed are on their way, so the tick's full allowance is sent
    assert scheduler.gaussian_budget(1e6, 0.3, 1.0, 240_000, 100, loop_s=0.24) == 3000
    # beyond the loop's bytes, a queue is subtracted
    assert scheduler.gaussian_budget(1e6, 0.3, 1.0, 340_000, 100, loop_s=0.24) == 2000


if __name__ == '__main__':
    test_budget_is_rate_times_tick_times_margin()
    test_backlog_is_subtracted_and_never_negative()
    test_known_cap_is_the_full_knowledge_rate()
    test_request_rate_is_used_as_given_with_no_ramp_and_no_fallback()
    test_report_loop_bytes_are_not_a_queue()
    print('ok')
