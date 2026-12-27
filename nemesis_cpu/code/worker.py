"""分散 CPU 学習の作業役：Transformer（TokenNet）の自己対戦 PPO を回し、
重みの差分を出してまとめ役が平均したモデルを受け取る。

cpu30m の worker.py と同じ仕組みだが、全結合のかわりに Transformer を学ぶ。
ネメシス側だけを学び、ナイトメア側は最終版v4（rival.pt）が固定で打つ。

    python -u -B worker.py --root /mnt/project-files/nemesis_cpu/run --worker 1 --max-minutes 9
"""
import argparse
import json
import math
import os
import random
import sys
import threading
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True)
ap.add_argument("--worker", type=int, required=True)
ap.add_argument("--local", type=Path, default=Path("/tmp/worker_local"))
ap.add_argument("--threads", type=int, default=os.cpu_count())
ap.add_argument("--max-minutes", type=float, default=0)
x = ap.parse_args()
os.environ.setdefault("OMP_NUM_THREADS", str(x.threads))
os.environ.setdefault("GOMP_SPINCOUNT", "1000")
for k in ("ONEDNN_PRIMITIVE_CACHE_CAPACITY", "LRU_CACHE_CAPACITY"):
    os.environ.setdefault(k, "32")

import ctypes
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import swb_core as sc
import feats
import fastnet as fn
from plus import OracleCritic, Pfsp
from share import read_bin, write_bin, read_json, write_json, numbered
from tokennet import A, NEG, OBS, TokenNet, ckpt, load, merge
from train_ppo import Arena, Decks, atomic_save
from train_token import Fc, Tok, Critic, critic_of, make_decks, extra_pp

ORC = 256
torch.set_num_threads(x.threads)
sc.load_bundle(str(HERE / "bundle.json"))
libc = ctypes.CDLL(None)


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ---- 重みの入れ物：方策ネットと critic の全パラメータを 1 本のベクトルにする ----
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
NAME = f"w{x.worker:02d}"
MINE = x.root / "work" / NAME
x.local.mkdir(parents=True, exist_ok=True)
MINE.mkdir(parents=True, exist_ok=True)


# ---- グローバルモデルの読み書き ----
def read_global(path):
    try:
        d = torch.load(path, map_location="cpu", weights_only=False)
        return d.get("head", {}), d["net"], d.get("critic")
    except Exception:
        return None


def newest_global(folder, after=-1):
    import re
    try:
        names = os.listdir(folder)
    except OSError:
        return None
    files = {}
    for n in names:
        m = re.fullmatch(r"g(\d+)\.pt", n)
        if m:
            files[int(m[1])] = folder / n
    for k in sorted(files, reverse=True):
        if k <= after:
            break
        r = read_global(files[k])
        if r is not None:
            return k, *r
    return None


# ---- モデルを用意する ----
focus = json.loads((HERE / "focus_nemesis.json").read_text())
dev = torch.device("cpu")

r = newest_global(x.root / "global")
if r is None:
    raise SystemExit("global/ にモデルがありません")
g_no, g_head, g_net_sd, g_critic_sd = r
net = load({"arch": "token", "cfg": TokenNet(torch.zeros(0, 0)).cfg, "model": g_net_sd})
net.to(dev)

teacher = Fc(HERE / "teacher.bin", dev, critic=True)
critic = Critic()
if g_critic_sd:
    critic.load_state_dict(g_critic_sd)
else:
    critic = critic_of(teacher.critic_sd, dev)

# [修正1] rival を固定の相手として使う。past_frac=1.0 で全スロットの相手側を rival が打つ
rival = Tok(load(torch.load(HERE / "rival.pt", map_location="cpu", weights_only=False)).to(dev).eval(), dev, lambda: torch.no_grad(), C["chunk"])

base_flat = pack_all(net, critic)

# [修正4] ppo_steps をグローバルモデルの見出しから引き継ぐ
ppo_steps = g_head.get("ppo_steps", 0)

seed = x.worker * 100_000 + int(time.time()) % 90_000
rng, gen = random.Random(seed), torch.Generator(device=dev).manual_seed(seed)
torch.manual_seed(seed)
N, T = C["envs"], C["horizon"]
# [修正1] past_frac=1.0: 全スロットで相手側を rival が打つ
# [修正] 相手を100% nightmare11-revive にする（make_decks の uniform プールを除外）
decks = make_decks(rng, focus=focus)
n_uniform = len(decks.weights) - len(focus["opponents"])
decks.weights = [0.0] * n_uniform + [1.0 / len(focus["opponents"])] * len(focus["opponents"])
ar = Arena(N, x.threads, decks, 1.0, seed, rng, 0.6)
extra_pp(ar, 0, N)
past_slot, seat = torch.from_numpy(ar.past).to(dev), torch.from_numpy(ar.my_seat)

# 最適化
decay = [p for p in net.parameters() if p.ndim > 1]
opt = torch.optim.AdamW([
    {"params": decay, "weight_decay": 1e-4},
    {"params": [p for p in net.parameters() if p.ndim < 2], "weight_decay": 0.0}
], lr=C["lr"], fused=True)
optc = torch.optim.AdamW(critic.parameters(), lr=C["lr"], weight_decay=1e-4, fused=True)

# [修正1] 相手は常に rival（固定の最終版v4ナイトメア）
past, past_name = rival, "rival_v4"

seq = max([0, *numbered(MINE, "d")])
steps, my_games, my_samples = 0, 0, 0
games_out, samples_out, last_out = 0, 0, time.time() - rng.random() * 30

log(f"{NAME} 開始：モデル {g_no} 番から。N={N}, T={T}, ppo_steps={ppo_steps}")

# ---- 受け渡し（裏スレッド）----
box = {"new": None, "stop": False}
box_lock = threading.Lock()


def fetch_loop():
    seen = g_no
    while not box["stop"]:
        try:
            r = newest_global(x.root / "global", seen)
            if r:
                seen = r[0]
                with box_lock:
                    box["new"] = r
        except Exception as e:
            log(f"受け取りでつまずきました（続けます）: {type(e).__name__}: {e}")
        time.sleep(5)


def in_back(f, *a, **k):
    def run():
        for i in range(5):
            try:
                return f(*a, **k)
            except OSError as e:
                log(f"書き込みでつまずきました（{i + 1} 回目）: {e}")
                time.sleep(3 * (i + 1))
    threading.Thread(target=run, daemon=False).start()


threading.Thread(target=fetch_loop, daemon=True).start()
snap_flat, snap_seq = None, None


def draw(lg, gen):
    u = torch.rand(lg.shape, device=lg.device, generator=gen).clamp_(1e-20, 1.0)
    return (lg - torch.log(-torch.log(u))).argmax(1)


me = Tok(net, dev, lambda: torch.no_grad(), C["chunk"])
b_obs = torch.zeros(T, N, OBS, dtype=torch.uint8, device=dev)
b_orc = torch.zeros(T, N, ORC, dtype=torch.uint8, device=dev)
b_mask = torch.zeros(T, N, A, dtype=torch.bool, device=dev)
b_act = torch.zeros(T, N, dtype=torch.long, device=dev)
b_dp = torch.zeros(T, N, dtype=torch.long, device=dev)
b_learn = torch.zeros(T, N, dtype=torch.bool, device=dev)
b_logp = torch.zeros(T, N, device=dev)
b_val = torch.zeros(T, N, device=dev)
b_rew = torch.zeros(T, N, device=dev)
b_done = torch.zeros(T, N, device=dev)

flat = lambda t: t.reshape(-1, *t.shape[2:])


def rollout():
    global my_games
    games, tally = 0, []
    with torch.inference_mode():
        for t in range(T):
            o_np, m_np = ar.obs.reshape(N, OBS), ar.mask.reshape(N, A)
            o = torch.from_numpy(o_np).to(dev)
            m = merge(o, torch.from_numpy(m_np).to(dev).bool())
            orc = torch.from_numpy(ar.orc.reshape(N, ORC)).to(dev)
            dp = torch.from_numpy(ar.dp.astype(np.int64)).to(dev)
            theirs = past_slot & (dp != seat.to(dev))
            b_obs[t], b_mask[t], b_orc[t], b_dp[t] = o.clone(), m, orc.clone(), dp
            b_val[t] = critic(o, orc).float()
            lg, _ = me(o, m)
            a = draw(lg, gen)
            # [修正1] theirs の手番は rival（固定v4ナイトメア）が打つ
            if theirs.any():
                i = theirs.nonzero().squeeze(1)
                a[i] = draw(past(o[i], m[i])[0], gen)
            b_act[t], b_logp[t] = a, torch.log_softmax(lg, 1).gather(1, a[:, None]).squeeze(1)
            b_learn[t] = ~theirs & (m.sum(1) > 1)
            acting = ar.dp.astype(np.int64)
            ar.step(a.cpu().numpy())
            b_rew[t] = torch.from_numpy(ar.rew).to(dev)
            b_done[t] = torch.from_numpy(ar.done.astype(np.float32)).to(dev)
            di = np.flatnonzero(ar.done)
            for i in di[ar.past[di]]:
                r = ar.rew[i]
                tally.append((0.5 if r == 0 else float((r > 0) == (acting[i] == ar.my_seat[i])), 1))
            games += len(di)
            ar.redeal(di)
            extra_pp(ar, 0, N)
        nv = critic(torch.from_numpy(ar.obs.reshape(N, OBS)).to(dev),
                     torch.from_numpy(ar.orc.reshape(N, ORC)).to(dev)).float()
        nd = torch.from_numpy(ar.dp.astype(np.int64)).to(dev)
        gam, last_a, adv = C.get("gamma", 1.0), torch.zeros(N, device=dev), torch.zeros(T, N, device=dev)
        for t in reversed(range(T)):
            s = torch.where(nd == b_dp[t], gam, -gam) * (1 - b_done[t])
            last_a = b_rew[t] + s * nv - b_val[t] + 0.95 * s * last_a
            adv[t], nv, nd = last_a, b_val[t], b_dp[t]
    w, k = sum(v for v, _ in tally), len(tally)
    my_games += games
    return games, adv, (w / k if k else float("nan"))


fit = lambda v, y: 1 - (v - y).square().mean() / (y.var() + 1e-8)


def learn_ppo(adv, ent, lr):
    global steps, ppo_steps
    obs, orc, mask, act, lrn, logp, ret = *map(flat, (b_obs, b_orc, b_mask, b_act, b_learn, b_logp)), flat(adv + b_val)
    can, fa = lrn.nonzero().squeeze(1), flat(adv)
    g = torch.zeros_like(fa)
    g[can] = (fa[can] - fa[can].mean()) / (fa[can].std() + 1e-8)
    keep = C.get("keep", 0.4)
    clip = C.get("clip", 0.2)
    top = can[g[can].abs().topk(max(1, int(len(can) * keep))).indices]
    top = top[torch.randperm(len(top), device=dev, generator=gen)]
    rows = torch.randperm(N * T, device=dev, generator=gen)
    batch = C.get("batch", 1024)
    k = max(1, round(len(rows) / batch))
    vo_frac = C.get("value_only", 0.2)
    out = []
    for idx, pi in zip(rows.chunk(k), top.tensor_split(k)):
        y = ret[idx]
        vc = critic(obs[idx], orc[idx]).float()
        nv = max(1, int(len(idx) * vo_frac))
        both = torch.cat([pi, idx[:nv]])
        m = mask[both].clone()
        m[len(pi):] = False
        logits, v = net(obs[both], m, C["chunk"])
        v, lp = v[len(pi):], torch.log_softmax(logits[:len(pi)], 1)
        ent_now = -(lp.exp() * lp.clamp(min=-30)).sum(1).mean()
        d = lp.gather(1, act[pi][:, None]).squeeze(1) - logp[pi]
        e = d.exp()
        gain = torch.min(e * g[pi], e.clamp(1 - clip, 1 + clip) * g[pi]).mean() * keep
        loss = -gain - ent * ent_now + 0.25 * (v - 0.5 * (y[:nv] + vc[:nv].detach())).square().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        # [修正4] warmup を短くし、ppo_steps を引き継ぐ
        warmup = C.get("warmup", 50)
        for q in opt.param_groups:
            q["lr"] = lr * min(1.0, (ppo_steps + 1) / max(1, warmup))
        if torch.isfinite(loss):
            opt.step()
        steps += 1
        ppo_steps += 1
        optc.zero_grad()
        (0.5 * (vc - y).square().mean()).backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        optc.step()
        with torch.no_grad():
            out.append(torch.stack([ent_now, ((e - 1) - d).mean(), ((e - 1).abs() > clip).float().mean(), fit(v, y[:nv]), fit(vc, y)]))
    return np.array(torch.stack(out).mean(0).tolist())


# ---- 本番のループ ----
t0 = t_log = time.time()
g_log, upd, tr, tl, stat = 0, 0, 0.0, 0.0, np.zeros(5)
while True:
    # ---- 新しいモデルを受け取る
    with box_lock:
        new, box["new"] = box["new"], None
    if new:
        n, head, new_net_sd, new_critic_sd = new
        # 新しいベースを作る
        tmp_net = load({"arch": "token", "cfg": net.cfg, "model": new_net_sd})
        tmp_critic = Critic()
        if new_critic_sd:
            tmp_critic.load_state_dict(new_critic_sd)
        else:
            tmp_critic = critic
        new_base = pack_all(tmp_net, tmp_critic)
        current_flat = pack_all(net, critic)
        if snap_seq is not None and head.get("used", {}).get(NAME, 0) >= snap_seq:
            progress = current_flat - snap_flat
            snap_seq = None
        else:
            progress = current_flat - base_flat
            if snap_seq is not None:
                snap_flat = new_base + (snap_flat - base_flat)
        unpack_all(new_base + progress, net, critic)
        base_flat = new_base
        # [修正4] ppo_steps を引き継ぐ
        ppo_steps = head.get("ppo_steps", ppo_steps)
        g_no, g_head = n, head
        log(f"モデル {n} 番を受け取りました（ppo_steps={ppo_steps}）")

    if g_head.get("done"):
        log("終わりの合図を受け取りました")
        break
    if x.max_minutes and time.time() - t0 > 60 * x.max_minutes:
        break

    # ---- 差分を出す
    round_sec = C.get("round_sec", 150)
    if snap_seq is None and time.time() - last_out > round_sec and samples_out > 0:
        delta = pack_all(net, critic) - base_flat
        if not torch.isfinite(delta).all():
            log("重みが壊れたので、まとめたモデルからやり直します")
            unpack_all(base_flat, net, critic)
            decay = [p for p in net.parameters() if p.ndim > 1]
            opt = torch.optim.AdamW([
                {"params": decay, "weight_decay": 1e-4},
                {"params": [p for p in net.parameters() if p.ndim < 2], "weight_decay": 0.0}
            ], lr=C["lr"], fused=True)
            optc = torch.optim.AdamW(critic.parameters(), lr=C["lr"], weight_decay=1e-4, fused=True)
            samples_out = 0
            continue
        seq += 1
        snap_flat, snap_seq = pack_all(net, critic), seq
        in_back(write_bin, MINE / f"d{seq:05d}.bin", delta, True,
                worker=NAME, seq=seq, base=g_no, games=games_out, samples=samples_out)
        games_out, samples_out, last_out = 0, 0, time.time()

    # [修正1] 相手は常に rival（固定）。切り替えない

    # ---- 対局と学習
    left = max(0.0, 1 - g_head.get("samples", 0) / C.get("goal_samples", 1e9)) if C.get("goal_samples") else 1.0
    ta = time.time()
    g, adv, vs = rollout()
    tb = time.time()
    lr = C["lr_end"] + (C["lr"] - C["lr_end"]) * 0.5 * (1 - math.cos(math.pi * left))
    ent = C["ent_end"] + (C["ent"] - C["ent_end"]) * left
    stat += learn_ppo(adv, ent, lr)
    tr += tb - ta
    tl += time.time() - tb
    upd += 1
    games_out += g
    samples_out += N * T
    my_samples += N * T
    g_log += g
    if upd % 10 == 0:
        libc.malloc_trim(0)
    if time.time() - t_log > 60:
        k, dt = max(1, upd - getattr(log, "u", 0)), time.time() - t_log
        log.u = upd
        s = stat / k
        row = {"worker": NAME, "speed_samples": round(my_samples / (time.time() - t0)), "speed_games": round(g_log / dt, 1),
               "games": my_games, "samples": my_samples, "model": g_no, "steps": steps, "ppo_steps": ppo_steps,
               "ent": round(s[0], 3), "kl": round(s[1], 5), "clip": round(s[2], 3), "ev": round(s[3], 3), "ev_oracle": round(s[4], 3),
               "waiting": snap_seq is not None, "vs_rival": round(vs, 3) if not math.isnan(vs) else None, "time": time.time()}
        log(f"毎秒 {my_samples / (time.time() - t0):.0f} 局面・{g_log / dt:.1f} 局/秒（対局 {tr / dt:.0%}・学習 {tl / dt:.0%}）"
            f"｜通算 {my_samples / 1e6:.2f}M 局面・{my_games:,} 局｜モデル {g_no} 番・vs rival {vs:.1%}"
            f"｜エントロピー {s[0]:.3f}・KL {s[1]:.4f}・clip {s[2]:.2f}・説明率 {s[3]:.2f}（隠れ情報つき {s[4]:.2f}）")
        write_json(x.local / "state.json", row)
        in_back(write_json, MINE / "status.json", row)
        t_log, g_log, tr, tl, stat = time.time(), 0, 0.0, 0.0, np.zeros(5)

box["stop"] = True
# 最後の差分を出す
if samples_out > 0:
    delta = pack_all(net, critic) - base_flat
    if torch.isfinite(delta).all():
        seq += 1
        write_bin(MINE / f"d{seq:05d}.bin", delta, True,
                  worker=NAME, seq=seq, base=g_no, games=games_out, samples=samples_out)
log(f"{NAME} 終了：通算 {my_samples / 1e6:.2f}M 局面・{my_games:,} 局")
