"""python edge/test_server_egress.py: server_egress.per_second on a synthetic conn_log (a connection that starts inside the window counts from 0)."""
import numpy as np
import pandas as pd
from server_egress import per_second

c = pd.DataFrame({'connection': [1] * 4 + [2] * 3, 'epoch_ms': [0, 1000, 2000, 3000, 1500, 2500, 3500], 'udp_rx_bytes': [0, 100, 300, 600, 50, 80, 200]})
s = per_second(c, 'udp_rx_bytes', 0, 3000)
assert list(s) == [100 + 0, 200 + 50, 300 + 30 - 0], s  # second 0-1000: c1 +100; 1000-2000: c1 +200, c2 (50 at 1500) +50; 2000-3000: c1 +300, c2 +30
print('ok')
