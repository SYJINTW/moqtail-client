import pandas as pd
import shutil
from pathlib import Path
from PIL import Image

TOTAL_TRACES = 500
RAW_DIR = Path("/home/syjintw/Desktop/vvs/output-3dgs/raw")
PLAYBACK_DIR = Path("/home/syjintw/Desktop/vvs/output-3dgs/playback")
LOG_PATH = "/home/syjintw/Desktop/vvs/output-3dgs/render_log.csv"
WIDTH, HEIGHT = 800, 800  # 跟你 Rust 端的解析度一致

PLAYBACK_DIR.mkdir(exist_ok=True)

log = pd.read_csv(LOG_PATH)
rendered_indices = set(log["trace_index"])
missing = sorted(set(range(TOTAL_TRACES)) - rendered_indices)
print(f"總共 {TOTAL_TRACES} 格，log 記錄渲染 {len(rendered_indices)} 格")

missing_files = [i for i in range(TOTAL_TRACES) if not (RAW_DIR / f"frame_{i:04d}.png").exists()]
print(f"實際檔案缺失: {len(missing_files)} 格 -> {missing_files}")

black_frame = Image.new("RGB", (WIDTH, HEIGHT), (0, 0, 0))

last_valid_path = None
for i in range(TOTAL_TRACES):
    src = RAW_DIR / f"frame_{i:04d}.png"
    dst = PLAYBACK_DIR / f"frame_{i:04d}.png"

    if src.exists():
        shutil.copy(src, dst)
        last_valid_path = src
    elif last_valid_path is not None:
        shutil.copy(last_valid_path, dst)  # 中間/結尾缺號：沿用上一張
    else:
        black_frame.save(dst)  # 開頭還沒有任何畫面：存黑屏