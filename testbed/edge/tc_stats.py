"""A relay port's shaper counters (shaper/gsmoqt-shape) from `tc -s qdisc show` output, for both layouts the shaper has had.
Old: everything on lo, `qdisc tbf <port+8192 in hex>: parent ...` and `qdisc netem <port in hex>: parent ...` (a dump of
`dev lo` only). New: per port a device gs<port>, `qdisc netem 1: dev gs<port> root ...` with `qdisc tbf 2: dev gs<port>
parent 1:1 ...` below it (a dump of all devices). In both, netem is the parent of tbf, so netem's dropped counts its own
random losses plus every packet its child tbf dropped at the cap.
tc_stats.log: a line with the epoch seconds, then one dump, once a second."""
import re

HEAD = re.compile(r'qdisc (tbf|netem) ([0-9a-f]+): (?:dev gs(\d+) )?(?:root|parent \S+)')
RATE = re.compile(r' rate (\d+(?:\.\d+)?)([KMG]?)bit ')
STATS = re.compile(r'Sent (\d+) bytes \d+ pkt \(dropped (\d+), overlimits (\d+) requeues \d+\)\s*backlog (\d+)([KM]?)b')
UNIT = {'': 1e-6, 'K': 1e-3, 'M': 1.0, 'G': 1e3}
SIZE = {'': 1, 'K': 1024, 'M': 1024 ** 2}  # tc prints a large backlog as 178Kb, in powers of 1024
OLD_TBF_OFFSET = 8192  # old layout: the tbf of a port has handle port + 8192


def qdiscs(dump: str):
    """(kind, port, sent bytes, dropped, overlimits, backlog bytes, rate Mbit/s or None for netem) of every tbf and netem
    qdisc of the shaper in one dump, of either layout."""
    for block in re.split(r'(?=^qdisc )', dump, flags=re.M):
        h, s = HEAD.match(block), STATS.search(block)
        if h and s:
            kind, handle, dev_port = h.groups()
            port = int(dev_port) if dev_port else int(handle, 16) - (OLD_TBF_OFFSET if kind == 'tbf' else 0)
            r = RATE.search(block.split('\n', 1)[0]) if kind == 'tbf' else None
            sent, drops, over, backlog, size = s.groups()
            yield kind, port, int(sent), int(drops), int(over), int(backlog) * SIZE[size], float(r[1]) * UNIT[r[2]] if r else None


def counters(dump: str, kind: str, port: int):
    """(sent bytes, dropped, overlimits, backlog bytes, rate Mbit/s or None) of the `kind` ('tbf' or 'netem') qdisc of the
    relay `port` in one dump; None when the dump has none."""
    return next((q[2:] for q in qdiscs(dump) if q[:2] == (kind, port)), None)


def log_counters(text: str, kind: str, port: int):
    """[(epoch s, sent bytes, dropped, overlimits, backlog bytes, rate Mbit/s or None)] of the port's `kind` qdisc, one per
    sample of a tc_stats.log text that has it."""
    rows = []
    parts = re.split(r'^(\d+\.\d+)\n', text, flags=re.M)  # keeps the timestamps: [before, t, dump, t, dump ...]
    for t, dump in zip(parts[1::2], parts[2::2]):
        if c := counters(dump, kind, port):
            rows.append((float(t), *c))
    return rows
