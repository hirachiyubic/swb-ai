"""まとめ役：各台の差分を、対局数の重みで平均して 1 つのモデルに足し、配り直す。

状態は全部 global/ の見出しに入っているので、止まっても同じコマンドで続きから進む。
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fastnet import Space  # noqa: E402
from share import newest, numbered, read_bin, read_json, write_bin  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True)
ap.add_argument("--minutes", type=float, default=0, help="この時間で抜ける（0 = 終わりまで）")
x = ap.parse_args()
C = read_json(x.root / "config.json")
base = torch.load(HERE / "space.pt", weights_only=False)
sp = Space(base["args"], base["features"])
no, head, G = newest(x.root / "global", "g")
used, games = dict(head["used"]), head["games"]
t0, last = time.time(), head["time"]
got = {}   # (worker, 番号) → 対局数。差分の中身は読んだ順に acc へ足し込む（100 台分を同時に持つとメモリが足りない）
acc, sq = torch.zeros(sp.n), 0.0
print(f"モデル {no} 番・通算 {games / 1e6:.2f}M 局から", flush=True)


def scan():
    global sq
    for d in sorted((x.root / "work").glob("w*")) if (x.root / "work").exists() else []:
        for seq, f in sorted(numbered(d, "d").items()):
            if seq > used.get(d.name, 0) and (d.name, seq) not in got and (r := read_bin(f)):
                if torch.isfinite(r[1]).all() and len(r[1]) == sp.n:
                    k = r[0]["games"]
                    acc.add_(r[1], alpha=k)
                    sq += k * float(r[1].square().sum())
                    got[d.name, seq] = k


def measure(games):
    """新しい節目のモデルを、始めのモデル・1 つ前の節目と戦わせる（裏で。まとめ役のマシンは計算が空いている）。結果は eval.txt に足す。"""
    d = x.root / "steps"
    files = sorted(d.glob("step_*M.pt"), key=lambda f: float(f.stem[5:-1]))
    new, old = files[-1], files[:-1]
    pairs = [(old[0], "decks15.json", "ranked", 12000), (old[0], "held15.json", "held", 6000)] + ([(old[-1], "decks15.json", "ranked", 12000)] if len(old) > 1 else []) if old else []
    cmds = [" ".join([sys.executable, "-W", "ignore", "-B", str(HERE / "fduel.py"), str(new), str(o), "--decks", str(HERE / k), "--kinds", kind, "--games", str(n), "--swap"]) for o, k, kind, n in pairs]
    if cmds:
        with open(x.root / "eval.txt", "a") as f:
            subprocess.Popen(["sh", "-c", "; ".join(cmds)], stdout=f, stderr=subprocess.STDOUT, start_new_session=True)


while not head.get("done"):
    C = read_json(x.root / "config.json") or C  # 途中で目標の局数などを変えても、次のまとめから効く
    if x.minutes and time.time() - t0 > 60 * x.minutes:
        break
    if (x.root / "stop").exists():  # 途中でやめる合図。モデルはそのままで、全部の台に終わりを伝える
        no += 1
        head = {"games": games, "used": used, "seen": head.get("seen", {}), "done": True, "time": time.time()}
        write_bin(x.root / "global" / f"g{no:06d}.bin", G, False, **{k: v for k, v in head.items() if k != "time"})
        break
    scan()
    # この 10 分に差分を出した台がそろうか、前の回から round_sec の 1.5 倍たったらまとめる
    now = time.time()
    active = {w for w, t in head.get("seen", {}).items() if now - t < 600}
    ready = {w for w, _ in got}
    if not got or not (active <= ready and now - last > C["round_sec"] * 0.5 or now - last > C["round_sec"] * 1.5):
        time.sleep(3)
        continue
    total = sum(got.values())
    step = acc / total
    G = G + step * C.get("outer_lr", 1.0)
    # 台どうしの向きのそろい具合（1 = 全員同じ、1/台数 = ばらばら）
    agree = float(step.square().sum()) / max(1e-12, sq / total)
    for w, s in got:
        used[w] = max(used.get(w, 0), s)
    seen = {**head.get("seen", {}), **{w: now for w in ready}}
    old_games, games, no = games, games + total, no + 1
    head = {"games": games, "used": used, "seen": seen, "done": games >= C.get("stop_games", C["goal_games"]), "time": time.time()}
    write_bin(x.root / "global" / f"g{no:06d}.bin", G, False, **{k: v for k, v in head.items() if k != "time"})
    if games // C["pool_games"] > old_games // C["pool_games"]:
        write_bin(x.root / "pool" / f"p{no:06d}.bin", G[:sp.n_net], True, games=games)
    if games // C["step_games"] > old_games // C["step_games"] or head["done"]:
        (x.root / "steps").mkdir(exist_ok=True)
        torch.save(sp.ckpt(G, games=games), x.root / "steps" / f"step_{games / 1e6:.2f}M.pt")
        measure(games)
    row = {"model": no, "games": games, "workers": len(ready), "added": total, "sec": round(now - last), "norm": round(float(step.norm()), 4), "agree": round(agree, 3), "time": now}
    print(time.strftime("[%H:%M:%S]"), json.dumps(row), flush=True)
    with open(x.root / "merge.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    last, got, sq = now, {}, 0.0
    acc.zero_()
    # 自分たちが書いた古い受け渡しファイルだけ消す
    for n, f in numbered(x.root / "global", "g").items():
        if n <= no - 4:
            f.unlink(missing_ok=True)
    for w in used:
        for s, f in numbered(x.root / "work" / w, "d").items():
            if s <= used[w] - 2:
                f.unlink(missing_ok=True)
print("終わり" if head.get("done") else "時間で抜けました。同じコマンドで続きから", f"通算 {games / 1e6:.2f}M 局", flush=True)
