"""Reads config/gsmoqt.yaml, the one source of truth for experiment settings.
  Python: sys.path.insert(0, '<GS-MOQT>/config'); from cfg import CFG; CFG['render']['width']
  shell:  python3 config/cfg.py render.width        (lists print space-separated)
"""
import sys
from pathlib import Path

import yaml

CFG = yaml.safe_load((Path(__file__).resolve().parent / 'gsmoqt.yaml').read_text())

if __name__ == '__main__':
    v = CFG
    for k in sys.argv[1].split('.'):
        v = v[k]
    print(' '.join(map(str, v)) if isinstance(v, list) else v)
