"""1 つのコマンドで、準備・開始・再開・見守りをする。9 分ほどで戻るので、「終わりました」が出るまで同じコマンドをくり返す。

    python3 /mnt/project-files/cpu_token_classes/code/run.py --worker 7      作業役（番号は重ねない）
    python3 /mnt/project-files/cpu_token_classes/code/run.py --merge          まとめ役（1 台だけ）

学習は裏で動き続ける。もし止まっていたら、このコマンドがまとめたモデルから始め直す。
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--worker", type=int)
g.add_argument("--merge", action="store_true")
ap.add_argument("--root", type=Path, default=Path("/mnt/project-files/cpu_token_classes/runs/none"))
ap.add_argument("--code", type=Path, default=Path("/mnt/project-files/cpu_token_classes/code"))
ap.add_argument("--threads", type=int, default=os.cpu_count())
ap.add_argument("--prepare", action="store_true", help="準備だけして終わる")
ap.add_argument("--wait", type=float, default=9.5, help="見守る分数")
x = ap.parse_args()
t_end = time.time() + 60 * x.wait
name = "merge" if x.merge else f"w{x.worker:02d}"
code, local = Path.home() / "cpu_token" / "code", Path.home() / "cpu_token" / x.root.name / name
local.mkdir(parents=True, exist_ok=True)


def say(*a):
    print(*a, flush=True)


def prepare():
    code.mkdir(parents=True, exist_ok=True)
    for f in x.code.iterdir():
        if f.is_file() and (not (code / f.name).exists() or (code / f.name).read_bytes() != f.read_bytes()):
            shutil.copyfile(f, code / f.name)
    if subprocess.run([sys.executable, "-c", "import torch, numpy, swb_core"], capture_output=True).returncode:
        say("準備中（PyTorch とエンジンを入れます。1〜2 分）")
        whl = next(code.glob("swb_core-*.whl"))
        for args in (["numpy", "torch==2.16.0"], ["--no-deps", str(whl)]):
            for i in range(3):
                r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", *args], capture_output=True, text=True)
                if r.returncode == 0:
                    break
                time.sleep(5)
            else:
                raise SystemExit("準備に失敗しました:\n" + r.stderr[-1500:])


def alive():
    try:
        pid = int((local / "pid").read_text())
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().decode()
        return str(x.root) in cmd and ("merge.py" if x.merge else "worker.py") in cmd and "Z" != Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, ValueError):
        return False


def version():
    try:
        return (code / "VERSION").read_text().strip()
    except OSError:
        return ""


def update():
    """プログラムが新しくなっていたら、このマシンの作業役を止める（下のループが新しい版で始め直す）。"""
    old = (local / "version").read_text() if (local / "version").exists() else ""
    if x.merge or not alive() or old == version():
        return
    say("新しいプログラムに切り替えます")
    pid = int((local / "pid").read_text())
    os.kill(pid, signal.SIGTERM)
    for _ in range(20):
        time.sleep(1)
        if not alive():
            return
    os.kill(pid, signal.SIGKILL)
    time.sleep(2)


def start():
    env = {**os.environ, "OMP_NUM_THREADS": str(x.threads), "GOMP_SPINCOUNT": "1000", "THP_MEM_ALLOC_ENABLE": "1",
           "MALLOC_MMAP_THRESHOLD_": "8589934592", "MALLOC_TRIM_THRESHOLD_": "17179869184", "MALLOC_TOP_PAD_": "268435456"}
    cmd = [sys.executable, "-u", "-B", str(code / ("merge.py" if x.merge else "worker.py")), "--root", str(x.root)]
    if not x.merge:
        cmd += ["--worker", str(x.worker), "--threads", str(x.threads)]
    with open(local / "log.txt", "a") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, start_new_session=True)
    (local / "pid").write_text(str(p.pid))
    (local / "version").write_text(version())
    say("始めました")


def tail(n):
    try:
        return [l for l in (local / "log.txt").read_text().splitlines() if "Warning" not in l and "init." not in l][-n:]
    except OSError:
        return []


def done():
    t = tail(1)
    return bool(t) and ("終わりの合図" in t[0] or t[0].startswith("終わり"))


prepare()
if x.prepare:
    raise SystemExit(0)
update()
fails = 0
while True:
    if not alive():
        if done():
            say(tail(1)[0])
            say("終わりました。もう何もしなくて大丈夫です。")
            break
        fails += 1
        if fails > 3:
            raise SystemExit("3 回続けて止まりました。下のログをまとめ役に伝えてください\n" + "\n".join(tail(25)))
        start()
        time.sleep(15)
        continue
    if time.time() > t_end:
        say("\n".join(l[:200] for l in tail(1)))
        say("まだ続きます。同じコマンドをもう一度実行してください。")
        break
    time.sleep(5)
