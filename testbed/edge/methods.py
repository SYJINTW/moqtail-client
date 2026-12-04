"""The method table: paper name -> how edge/run_round.py runs it. A method is defined only here (README.md "The methods").
  internal  client-ranked: moqsplat, client_tiles, axis6 (dataset data/<scene>_<internal><suffix>); else the Gaussian
            selector's --policy
  suffix    dataset suffix (client-ranked); run_round.py adds the codec suffix (_spz8-8)
  client    client flags that define the method (client-ranked): ranking (--tile-model) and delivery
  selector  Gaussian selector flags that define the method (server-ranked)
  buffer    client buffer replacement the method brings (config buffer.policy: own), buffer_set its further buffer keys: ours evicts per MoQ
            object, the one with the lowest predicted quality contribution first, with no out-of-view-first step (user 2026-12-03;
            the submitted paper: buffer visibility-quality, whole tracks); the baselines' papers have no buffer control, so none (user
            2026-11-18: "no eviction for the systems who don't do eviction"): once full they keep what they hold
  tile_model  the exported tile quality model its clients read (config ml_tile_model.variant: own): ours and its ranking ablations the
            model fitted on every tile with the box's angles to the view's sides as inputs, used without the box test (user
            2026-12-03; the submitted paper: '', the scene's model behind the box test)
"""
import sys
from pathlib import Path
from typing import NamedTuple

DATA = Path(__file__).resolve().parents[1] / 'data'  # datasets, camera paths, network traces: testbed/data (gitignored; a folder or a link); a pinned copy's bin/py/data links to it. Its parent is the testbed (run_round.py G), whose parent the repo

CLIENT_RANKED = ('moqsplat', 'client_tiles', 'axis6')
RENAMED = {'pushpull': 'axis6'}  # internal names recorded runs carry (run.json method): runs before 2026-11-25 say pushpull


def internal(name):
    """A recorded run's internal method name (run.json method) under its current name."""
    return RENAMED.get(name, name)


def client_ranked(name):
    """Whether internal method name (current or as a recorded run carries it) ranks on the client."""
    return internal(name) in CLIENT_RANKED


def selector_role(k):
    """Name of a server's Gaussian selector k (run_round.py --gpu, one per GPU; viewer u ranks on selector u mod n): its
    log file, usage.csv role and run_monitor.py role."""
    return 'selector' if k == 0 else f'selector_{k}'


class Method(NamedTuple):
    internal: str
    suffix: str = ''
    client: str = ''
    selector: str = ''
    buffer: str = 'none'
    buffer_set: dict = {}
    tile_model: str = ''


METHODS = {
    'peer_to_peer': Method('global', selector='--weight screen_area', buffer='quality'),  # opacity² x projected area
    'peer_to_peer_volume': Method('global', selector='--weight volume', buffer='quality'),
    'peer_to_peer_surface_area': Method('global', selector='--weight surface_area', buffer='quality'),
    'vcuts': Method('tile_partial'),
    'single_order': Method('client_tiles', '_energy_surface', '--tile-model online --delivery share', buffer='quality',  # opacity² x surface area
                           buffer_set={'unit': 'object', 'quality_score': 'mean-held'}, tile_model='view_margins'),
    # Experiment 2: ours' dataset and everything of single_order except the ranking, no buffer limit (buffer none): the LTS policy
    # (V/d²), q̂ alone (the object's weight share left out), the object weight alone (no q̂; the online model only supplies the plan
    # the delivery needs, `--delivery weight` ignores its q̂ and holds out-of-view tiles back)
    'lts_policy': Method('client_tiles', '_energy_surface', '--tile-model visibility-distance --delivery rank'),
    'qhat_alone': Method('client_tiles', '_energy_surface', '--tile-model online --delivery rank', tile_model='view_margins'),
    'energy_alone': Method('client_tiles', '_energy_surface', '--tile-model online --delivery weight', tile_model='view_margins'),
    'single_order_volume': Method('client_tiles', '_energy', '--tile-model online --delivery share', buffer='quality'),
    # VCUTS_client: six orders per tile sorted by VCUTS's weight (opacity x projected area), VCUTS's tile quality model
    # on the client; each tile to its end, no buffer replacement
    'vcuts_client': Method('axis6', '_vcuts', '--tile-model online --delivery rank'),
    'tile_based': Method('client_tiles', '_file_order', '--tile-model visibility-distance --delivery rank'),
    'lts_like': Method('client_tiles', '_file_order', '--tile-model visibility-distance --delivery whole'),
    'moqsplat': Method('moqsplat'),
}


def dataset(scene, method, coding):
    """The dataset folder a method streams: client-ranked data/<scene>_<internal><suffix>[_<coding>], server-ranked the
    equal-count tiling (the server codes each batch itself)."""
    m = METHODS[method]
    if m.internal not in CLIENT_RANKED:
        return DATA / f'{scene}_equal_count'
    return DATA / f'{scene}_{m.internal}{m.suffix}{"" if coding == "raw" else "_" + coding}'


if __name__ == '__main__':  # python3 edge/methods.py <scene> <method> <coding>: prints the dataset folder
    print(dataset(*sys.argv[1:4]))
