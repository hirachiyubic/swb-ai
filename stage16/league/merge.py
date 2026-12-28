"""まとめ役：各台の差分を局面数で重み平均し、まとめたモデルに足す。1 台だけで動かす（学習はしない）。

    python -u -B merge.py --root RUN [--minutes 0]

状態はすべて共有フォルダにあるので、別の機械で同じコマンドを打てば続きから進む。
"""
import argparse
import json
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True)
ap.add_argument("--minutes", type=float, default=0)
x = ap.parse_args()
from common import *  # noqa: E402,F403
from share import newest, numbered, read_bin, read_json, write_bin  # noqa: E402
from tokennet import ckpt  # noqa: E402

C = read_json(x.root / "config.json")
net, critic = TokenNet(features()), Critic()
n_net, n_all = size(net), size(net, critic)
no, head, G = newest(x.root / "global", "g")
used, seen, samples, games = dict(head["used"]), dict(head["seen"]), head["samples"], head["games"]
f = x.root / "ema.bin"
ema = r[1] if (r := read_bin(f)) else G[:n_net].clone()
t0, last = time.time(), head["time"]
got, old, acc, sq = {}, set(), torch.zeros(n_all), 0.0  # 差分は読んだ順に足し込む（台数分を同時に持たない）
print(f"モデル {no} 番・通算 {samples / 1e6:.2f}M 局面から", flush=True)


def scan():
    global sq
    for d in sorted((x.root / "work").glob("w*")):
        for s, f in sorted(numbered(d, "d").items()):
            if s > used.get(d.name, 0) and (d.name, s) not in got and (d.name, s) not in old and (r := read_bin(f)) and len(r[1]) == n_all and torch.isfinite(r[1]).all():
                if r[0].get("ver") != C["ver"]:  # 前の版のプログラムが出した差分は使わない
                    old.add((d.name, s))
                    continue
                k = r[0]["samples"]
                acc.add_(r[1], alpha=k / SCALE)
                sq += k * float((r[1][:n_net] / SCALE).square().sum())
                got[d.name, s] = k, r[0]["games"]


def put(done):
    global head
    head = {"samples": samples, "games": games, "used": used, "seen": seen, "done": done, "time": time.time()}
    write_bin(x.root / "global" / f"g{no:06d}.bin", G, False, **{k: v for k, v in head.items() if k != "time"})


def save(name):
    (x.root / "steps").mkdir(exist_ok=True)
    unpack(ema, net)
    torch.save(ckpt(net, count={"samples": samples, "games": games}), x.root / "steps" / name)


while not head.get("done"):
    if x.minutes and time.time() - t0 > 60 * x.minutes:
        break
    if (x.root / "stop").exists():  # 途中でやめる合図
        no += 1
        put(True); save("last.pt")
        break
    scan()
    now = time.time()
    active, ready = {w for w, t in seen.items() if now - t < 420}, {w for w, _ in got}
    if not got or not (active <= ready and now - last > C["round_sec"] * 0.5 or now - last > C["round_sec"] * 1.6):
        time.sleep(2)
        continue
    total = sum(k for k, _ in got.values())
    step = acc / total
    agree = float(step[:n_net].square().sum()) / max(1e-20, sq / total)  # 台どうしの向きのそろい具合（1 = 同じ、1/台数 = ばらばら）
    G = G + C.get("outer", 1.0) * step  # 平均すると台ごとのばらつきが消えて 1 歩が小さくなるので、大きめに進める設定
    for w, s in got:
        used[w] = max(used.get(w, 0), s); seen[w] = now
    before, samples, games, no = samples, samples + total, games + sum(g for _, g in got.values()), no + 1
    if before < C["critic_samples"]:
        ema = G[:n_net].clone()
    else:
        ema = ema + (G[:n_net] - ema) * min(1.0, total / C["ema_samples"])
    put(samples >= C["goal_samples"])
    write_bin(x.root / "ema.bin", ema, False, samples=samples)
    crossed = lambda every: samples // every > before // every  # noqa: E731
    if crossed(C["pool_samples"]) and samples > C["critic_samples"]:
        write_bin(x.root / "pool" / f"p{no:06d}.bin", ema, True, samples=samples)
    if crossed(C["step_samples"]) or head["done"]:
        save(f"step_{samples / 1e6:06.1f}M.pt")
    row = {"model": no, "samples": samples, "games": games, "workers": len(ready), "added": total, "sec": round(now - last), "norm": round(float(step[:n_net].norm()), 4), "agree": round(agree, 3), "time": now}
    print(time.strftime("[%H:%M:%S]"), json.dumps(row), flush=True)
    with open(x.root / "merge.jsonl", "a") as h:
        h.write(json.dumps(row) + "\n")
    last, got, sq = now, {}, 0.0
    acc.zero_()
    for n, f in numbered(x.root / "global", "g").items():  # 自分たちが書いた古い受け渡しファイルだけ消す
        if n <= no - 4:
            f.unlink(missing_ok=True)
    for w in used:
        for s, f in numbered(x.root / "work" / w, "d").items():
            if s <= used[w] - 2:
                f.unlink(missing_ok=True)
print("終わり" if head.get("done") else "時間で抜けました。同じコマンドで続きから", f"通算 {samples / 1e6:.2f}M 局面", flush=True)
