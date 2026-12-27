"""分散 CPU 学習のまとめ役：各作業役の重みの差分を対局数で重み平均し、新しいモデルに足す。

cpu30m の merge.py と同じ仕組み。差分のベース番号は見ない（古いモデルを元にした差分でも方向は使える）。

    python -u -B merge.py --root /mnt/project-files/nemesis_cpu/run [--max-minutes 60]
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True)
ap.add_argument("--max-minutes", type=float, default=0)
x = ap.parse_args()

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from share import read_bin, write_json, read_json, numbered
from tokennet import TokenNet, load, ckpt
from train_token import Critic


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def read_global(path):
    try:
        d = torch.load(path, map_location="cpu", weights_only=False)
        return d.get("head", {}), d["net"], d.get("critic")
    except Exception:
        return None


def write_global(path, head, net_sd, critic_sd=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    torch.save({"head": head, "net": net_sd, "critic": critic_sd}, tmp)
    os.replace(tmp, str(path))


def pack_all(net, critic):
    return torch.cat([p.data.flatten().float() for p in net.parameters()]
                     + [p.data.flatten().float() for p in critic.parameters()])


def unpack_all(flat, net, critic):
    off = 0
    with torch.no_grad():
        for p in net.parameters():
            n = p.numel()
            p.data.copy_(flat[off:off + n].reshape(p.shape))
            off += n
        for p in critic.parameters():
            n = p.numel()
            p.data.copy_(flat[off:off + n].reshape(p.shape))
            off += n


# ---- 設定を読む ----
C = read_json(x.root / "config.json")
if C is None:
    raise SystemExit("config.json がまだありません")

# ---- 現在のモデルを読む ----
gdir = x.root / "global"
gfiles = {}
for n in os.listdir(gdir):
    m = re.fullmatch(r"g(\d+)\.pt", n)
    if m:
        gfiles[int(m[1])] = gdir / n
if not gfiles:
    raise SystemExit("global/ にモデルがありません")
g_no = max(gfiles)
r = read_global(gfiles[g_no])
if r is None:
    raise SystemExit(f"g{g_no:05d}.pt が読めません")
g_head, g_net_sd, g_critic_sd = r
net = load({"arch": "token", "cfg": TokenNet(torch.zeros(0, 0)).cfg, "model": g_net_sd})
critic = Critic()
if g_critic_sd:
    critic.load_state_dict(g_critic_sd)
G = pack_all(net, critic)
n_params = G.shape[0]

used = dict(g_head.get("used", {}))
total_games = g_head.get("games", 0)
total_samples = g_head.get("samples", 0)
total_ppo_steps = g_head.get("ppo_steps", 0)
log(f"モデル {g_no} 番から開始（通算 {total_samples / 1e6:.2f}M 局面・{total_games:,} 局・{n_params:,} パラメータ）")

# 定期評価（30〜40分ごと）
import subprocess
eval_proc = None
eval_interval = 1800  # 30 分
last_eval = 0  # 最初のモデルは即座に評価

# [修正2] cpu30m と同じ方式：差分を対局数で重みづけして足し込む。ベース番号は見ない
got = {}   # (worker, seq) → (games, samples)
acc = torch.zeros(n_params)
sq = 0.0
last = g_head.get("time", time.time())
t0 = time.time()


def scan():
    global sq
    work = x.root / "work"
    if not work.exists():
        return
    seen = g_head.setdefault("seen", {})
    now = time.time()
    for d in sorted(work.glob("w*")):
        if not d.is_dir():
            continue
        # status.json があれば seen に登録（差分がまだなくても active に入る）
        st = d / "status.json"
        if d.name not in seen and st.exists():
            try:
                sj = read_json(st)
                if sj:
                    seen[d.name] = sj.get("time", now)
            except Exception:
                pass
        for s, f in sorted(numbered(d, "d").items()):
            if s > used.get(d.name, 0) and (d.name, s) not in got:
                r = read_bin(f)
                if r and torch.isfinite(r[1]).all() and len(r[1]) == n_params:
                    samp = r[0].get("samples", 1)
                    acc.add_(r[1], alpha=samp)
                    sq += samp * float(r[1].square().sum())
                    got[d.name, s] = (samp, r[0].get("games", 0))


while not g_head.get("done"):
    if x.max_minutes and time.time() - t0 > 60 * x.max_minutes:
        break
    if (x.root / "stop").exists():
        g_no += 1
        g_head = {"games": total_games, "samples": total_samples, "ppo_steps": total_ppo_steps,
                   "used": used, "seen": g_head.get("seen", {}), "done": True, "time": time.time()}
        unpack_all(G, net, critic)
        write_global(gdir / f"g{g_no:05d}.pt", g_head,
                      {k: v.clone() for k, v in net.state_dict().items()},
                      {k: v.clone() for k, v in critic.state_dict().items()})
        break

    # 評価結果を拾う
    if eval_proc is not None:
        ret = eval_proc.poll()
        if ret is not None:
            out = eval_proc.stdout.read().strip()
            if out:
                log(f"評価結果: {out}")
            eval_proc = None

    scan()
    now = time.time()
    # cpu30m と同じ条件：最近の台がそろうか、前の回から round_sec × 1.5 たったらまとめる
    active = {w for w, t in g_head.get("seen", {}).items() if now - t < 600}
    ready = {w for w, _ in got}
    round_sec = C.get("round_sec", 150)
    if not got or not (active <= ready and now - last > round_sec * 0.5 or now - last > round_sec * 1.5):
        time.sleep(3)
        continue

    total_k = sum(samp for samp, _ in got.values())
    step = acc / total_k
    G = G + step * C.get("outer_lr", 1.0)
    agree = float(step.square().sum()) / max(1e-12, sq / total_k)

    for (w, s) in got:
        used[w] = max(used.get(w, 0), s)
    seen = {**g_head.get("seen", {}), **{w: now for w in ready}}
    added_samples = total_k
    added_games = sum(g for _, g in got.values())
    total_games += added_games
    total_samples += added_samples
    total_ppo_steps += max(1, added_samples // C.get("batch", 1024))
    g_no += 1

    g_head = {"games": total_games, "samples": total_samples, "ppo_steps": total_ppo_steps,
               "used": used, "seen": seen, "done": total_samples >= C.get("goal_samples", 1e18), "time": now}
    # [修正3] critic もグローバルモデルに保存する
    unpack_all(G, net, critic)
    write_global(gdir / f"g{g_no:05d}.pt", g_head,
                  {k: v.clone() for k, v in net.state_dict().items()},
                  {k: v.clone() for k, v in critic.state_dict().items()})

    row = {"model": g_no, "games": total_games, "samples": total_samples, "workers": len(ready),
           "added_games": added_games, "added_samples": added_samples,
           "sec": round(now - last), "norm": round(float(step.norm()), 4), "agree": round(agree, 3), "time": now}
    log(json.dumps(row))
    with open(x.root / "merge.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")

    last, got, sq = now, {}, 0.0
    acc.zero_()

    # 定期評価を起動
    if eval_proc is not None:
        ret = eval_proc.poll()
        if ret is not None:
            eval_proc = None
    if eval_proc is None and now - last_eval > eval_interval:
        gpath = gdir / f"g{g_no:05d}.pt"
        cmd = [sys.executable, "-u", "-I", "-B", str(HERE / "eval_model.py"),
               "--model", str(gpath), "--rival", str(HERE / "rival.pt"),
               "--focus", str(HERE / "focus_nemesis.json"),
               "--games", "2000", "--threads", "2",
               "--out", str(x.root / "eval.jsonl")]
        eval_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        last_eval = now
        log(f"評価を開始しました（モデル {g_no} 番・2000局）")

    # 過去のモデルを保存（20 回ごと）
    if g_no % 20 == 0:
        pool = x.root / "pool"
        pool.mkdir(parents=True, exist_ok=True)
        torch.save(ckpt(net), pool / f"s{total_samples / 1e6:09.2f}.pt")

    # 古いグローバルモデルを消す（最新の 5 つだけ残す）
    for n, f in sorted(numbered(gdir, "g").items()):
        if n <= g_no - 5:
            try:
                f.unlink()
            except OSError:
                pass
    # 古い差分を消す
    for w in used:
        for s, f in numbered(x.root / "work" / w, "d").items():
            if s <= used[w] - 2:
                f.unlink(missing_ok=True)

    if g_head.get("done"):
        log(f"目標の {C.get('goal_samples', 0) / 1e6:.0f}M 局面に達したので終わります")
        break

# 評価の結果を表示
if eval_proc is not None:
    eval_proc.wait(timeout=600)
    out = eval_proc.stdout.read().strip()
    if out:
        log(f"評価結果: {out}")

log(f"{'終わり' if g_head.get('done') else '時間で抜けました'} 通算 {total_samples / 1e6:.2f}M 局面・{total_games:,} 局")
