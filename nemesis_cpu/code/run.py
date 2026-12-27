"""分散 CPU 学習のうち、指定した役を起動する。

    python -u -B run.py --worker N    # 作業役（N = 1, 2, ...）
    python -u -B run.py --merge       # まとめ役

各セッションがまず PyTorch と swb_core を入れてから学習を始める。
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "run"

ap = argparse.ArgumentParser()
ap.add_argument("--worker", type=int, default=0)
ap.add_argument("--merge", action="store_true")
ap.add_argument("--max-minutes", type=float, default=9)
x = ap.parse_args()


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def run(cmd):
    subprocess.run(cmd, shell=True, check=True)


# ---- 準備 ----
log("準備を始めます")
try:
    import torch
    log(f"PyTorch {torch.__version__} はすでに入っています")
except ImportError:
    log("PyTorch を入れます")
    run("pip install -q torch --index-url https://download.pytorch.org/whl/cpu 2>&1 | tail -3")

whl = list(HERE.glob("swb_core-*.whl"))
if whl:
    try:
        import swb_core
        log("swb_core はすでに入っています")
    except ImportError:
        log("swb_core を入れます")
        run(f"pip install -q {whl[0]} 2>&1 | tail -3")

# ---- 起動 ----
if x.merge:
    log("まとめ役を起動します")
    os.execvp(sys.executable, [sys.executable, "-u", "-B", str(HERE / "merge.py"),
                                "--root", str(ROOT), "--max-minutes", str(x.max_minutes)])
elif x.worker:
    log(f"作業役 {x.worker} を起動します")
    os.execvp(sys.executable, [sys.executable, "-u", "-B", str(HERE / "worker.py"),
                                "--root", str(ROOT), "--worker", str(x.worker),
                                "--max-minutes", str(x.max_minutes)])
else:
    print("--worker N か --merge を指定してください")
    sys.exit(1)
