"""Replay a network trace on one relay port: every trace step sets that port's cap with shaper/gsmoqt-shape.

Trace: CSV time_s,rate_mbps[,loss_pct,delay_ms] (data/make_net_traces.py). Row k applies from start + time_s[k]; after the
last row the trace starts again (as mahimahi does). The shaper takes whole Mbit/s >= 1, so the rate is rounded, at least
1. Loss and delay are constants (--loss, --delay), or "trace" to take the trace's columns.
Log (--log): one row per step: wall clock, trace time, rate in the trace, rate applied, loss, delay, and how long the
shaper call took. A step holds the shaper lock shared, so the steps of all ports run side by side: on a port the first
step shaped, it changes only that port's qdiscs in place. The first step (--set-first) and edge/run_round.py's set and
clear build or remove a port's device, qdiscs and filter and hold it exclusive. With one lock for every call, 30-60 viewers'
steps (about 40 ms each) queue past a second, and the trace plays slower than its clock.
A refused shaper call is retried up to 5 times (tries column; "failed" in applied_mbps if all fail). Runs until killed
or --duration s. --set-first: set the first step once and exit (before the viewer connects, so QUIC's first round
trips already carry the trace's delay).
usage: python3 shaper/net_trace_replay.py PORT TRACE (--log LOG.csv | --set-first | --clear) [--loss 0|trace] [--delay 0|trace] [--queue-kb KB]
Queue in front of the cap (the one rule, .claude/trace_replay_queue.md): the trace's time-weighted mean rate x its mean round trip (the delay column
or --delay) when that is above 0, else --queue-kb (the config's network.queue_kb, 200 by default); logged per step in queue_kb.
"""
import argparse
import csv
import subprocess
import time

SHAPE = ["flock", "/tmp/gsmoqt-shape.lock", "sudo", "-n", "/usr/local/sbin/gsmoqt-shape", "set"]
STEP = ["flock", "--shared", *SHAPE[1:]]  # an in-place change of one port's qdiscs


def step(r, a):
    """(rate Mbit/s, loss %, delay ms) of one trace row as the shaper takes them."""
    rate = max(1, round(float(r["rate_mbps"])))
    loss = str(min(50.0, float(r["loss_pct"]))) if a.loss == "trace" else a.loss  # the shaper takes 0-50 %
    delay = str(round(float(r["delay_ms"]))) if a.delay == "trace" else a.delay
    return rate, loss, delay


def bandwidth_delay_kb(rows, a):
    """Bandwidth-delay product of the trace in kB, rate and delay averaged over the time each step is in force (router buffer =
    rate x RTT; Villamizar & Song 1994), within the shaper's 3-10000; None when the round trip is 0."""
    t = [float(r["time_s"]) for r in rows]
    hold = [y - x for x, y in zip(t, t[1:])]
    hold.append(hold[-1] if hold else 1.0)  # the last step lasts as long as the one before it
    total = sum(hold)
    rate = sum(float(r["rate_mbps"]) * h for r, h in zip(rows, hold)) / total
    delay = sum(float(step(r, a)[2]) * h for r, h in zip(rows, hold)) / total
    return min(10000, max(3, round(rate * 1e6 / 8 * delay / 1e3 / 1e3))) if delay > 0 else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("port", type=int)
    ap.add_argument("trace")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--log")
    mode.add_argument("--set-first", action="store_true")
    mode.add_argument("--clear", action="store_true", help="remove the port's shaping and exit")
    ap.add_argument("--loss", default="0")
    ap.add_argument("--delay", default="0")
    ap.add_argument("--queue-kb", type=int, default=200, help="queue when the trace has no round trip (else one bandwidth-delay product)")
    ap.add_argument("--duration", type=float, default=float("inf"))
    a = ap.parse_args()
    if not 3 <= a.queue_kb <= 10000:
        raise SystemExit("--queue-kb must be 3-10000")
    if a.clear:
        raise SystemExit(subprocess.run(SHAPE[:-1] + ["clear", str(a.port)]).returncode)
    rows = list(csv.DictReader(open(a.trace)))
    queue = bandwidth_delay_kb(rows, a) or a.queue_kb
    if a.set_first:
        rate, loss, delay = step(rows[0], a)
        for _ in range(5):  # the shaper sometimes refuses (module doc)
            if subprocess.run(SHAPE + [str(a.port), str(rate), delay, loss, f"{queue}kb"]).returncode == 0:
                return
        raise SystemExit(f"shaper refused the first step on port {a.port} 5 times")
    times = [float(r["time_s"]) for r in rows]
    period = times[-1] + (times[1] - times[0] if len(times) > 1 else 1.0)
    with open(a.log, "w", newline="") as fh:
        log = csv.writer(fh)
        log.writerow(["wall_s", "trace_s", "trace_mbps", "applied_mbps", "loss_pct", "delay_ms", "call_ms", "tries", "queue_kb"])
        t0 = time.time()
        k = 0
        while True:
            r = rows[k % len(rows)]
            at = (k // len(rows)) * period + times[k % len(rows)]
            if at >= a.duration:
                break
            time.sleep(max(0.0, t0 + at - time.time()))
            rate, loss, delay = step(r, a)
            c0 = time.time()
            for tries in range(1, 6):  # the installed shaper sometimes refuses with many ports shaped (see module doc)
                if subprocess.run(STEP + [str(a.port), str(rate), delay, loss, f"{queue}kb"]).returncode == 0:
                    break
            else:
                rate = "failed"
            log.writerow([f"{c0:.3f}", f"{at:.1f}", r["rate_mbps"], rate, loss, delay, f"{(time.time() - c0) * 1000:.1f}", tries, queue])
            fh.flush()
            k += 1


if __name__ == "__main__":
    main()
