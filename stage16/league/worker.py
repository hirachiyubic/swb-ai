"""作業役：共有フォルダのまとめたモデルを受け取り、自己対戦 PPO で少し進めて、重みの差分を返す。

    python -u -B worker.py --root RUN --worker 1

- 対局はその場で作る。手を選ぶ計算は fasttoken.c か trunk.c、学習は trunk.c（順・逆とも C）。
- 手番の席の手は、その席を打つモデルだけが計算する（前の版は、相手の手番でも両方で計算していた）。
- はじめの critic_samples 局面は、隠れた情報を見る価値ネット（critic）だけを学ぶ。方策は動かさない。
- 差分は round_sec ごとに出し、まとまるのを待たずに学習を続ける。まとまったら、続きの分を新しいモデルに足し直す。
- 同じプロセスが動いている間は、オプティマイザの記憶と対局の途中の状態を持ち続ける。
"""
import argparse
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
ap.add_argument("--threads", type=int, default=os.cpu_count())
ap.add_argument("--minutes", type=float, default=0, help="この時間で抜ける（0 = 終わりの合図まで）")
x = ap.parse_args()
os.environ.setdefault("OMP_NUM_THREADS", str(x.threads))
from common import *  # noqa: E402,F403
import ctypes  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from share import newest, numbered, read_bin, read_json, write_bin, write_json  # noqa: E402
from tokennet import A, OBS, merge  # noqa: E402
from train_ppo import Arena  # noqa: E402
from train_token import draw, extra_pp  # noqa: E402

ORC = 256
CPU_NAME = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "")
torch.set_num_threads(x.threads)
libc = ctypes.CDLL(None)
load_bundle()
C = read_json(x.root / "config.json")
NAME = f"w{x.worker:02d}"
MINE = x.root / "work" / NAME


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


net, critic = TokenNet(features()), Critic()
net.eval()
n_net = size(net)
g_no, head, base = newest(x.root / "global", "g")
unpack(base, net, critic)
fast, me = fasttrunk.FastNet(net), Actor(net, x.threads)

seed = x.worker * 100_000 + int(time.time()) % 90_000
rng, gen = random.Random(seed), torch.Generator().manual_seed(seed)
torch.manual_seed(seed)
N, T = C["envs"], C["horizon"]
LG = League(C["league"], x.threads) if C["league"] else None
watch_decks(Arena)
ar = Arena(N, x.threads, cap_mirror(add_league(make_decks(rng, focus=focus_of(C["focus"])), C["league"], C["league_decks"]), (focus_of(C["focus"]) or {}).get("card_ids"), C.get("mirror_cap", 1.0)), C["past_frac"] + (C["league_frac"] if LG else 0), seed, rng, C["second_frac"])
lg_slot = torch.zeros(N, dtype=torch.bool)  # 相手の番を、デッキごとの練習相手が打つ枠
if LG:
    k_ = np.flatnonzero(ar.past)
    lg_slot[torch.from_numpy(k_[:round(N * C["league_frac"])])] = True
extra_pp(ar, 0, N)
past_slot, seat = torch.from_numpy(ar.past), torch.from_numpy(ar.my_seat)


def optimizers():
    a = torch.optim.AdamW([{"params": [p for p in net.parameters() if p.ndim > 1], "weight_decay": 1e-4},
                           {"params": [p for p in net.parameters() if p.ndim < 2], "weight_decay": 0.0}], lr=C["lr"], fused=True)
    return a, torch.optim.AdamW(critic.parameters(), lr=C["critic_lr"], weight_decay=1e-4, fused=True)


opt, optc = optimizers()
steps = 0  # このプロセスで方策を更新した回数（学習率のならし運転に使う）

# ---- 計算の確認：AMX の道がこの機械で合わなければ、AVX-512 の道で始め直す
o_, m_ = torch.from_numpy(ar.obs.reshape(N, OBS))[:96].clone(), torch.from_numpy(ar.mask.reshape(N, A))[:96].bool()
ok, check = selfcheck(net, o_, merge(o_, m_))
log("計算の確認", "合格" if ok else "不合格", check)
if not ok:
    if fasttrunk.LIB.tr_amx():
        os.execve(sys.executable, [sys.executable, "-u", "-B", *sys.argv], {**os.environ, "NO_AMX": "1"})
    raise SystemExit("C の計算が PyTorch と合いません")

# ---- 過去の自分・別のモデル（対局の past_frac で相手をする）
fixed = [HERE / f for f in C["foes"]]  # 絶対パスならそのまま
past, past_name = None, ""


def new_opponent():
    global past, past_name
    files = [*fixed, *numbered(x.root / "pool", "p").values()]
    f = rng.choice(files)
    if f.name == past_name:
        return
    if f.parent == x.root / "pool":
        r = read_bin(f)
        if r is None:
            return
        q = TokenNet(net.features.clone()).eval()
        unpack(r[1], q)
        past = Actor(q, x.threads)
    else:
        past = Fc(f, CPU) if f.suffix == ".bin" else Actor(net_of(f), x.threads)
    past_name = f.name


z = lambda *s, t=torch.float32: torch.zeros(T, N, *s, dtype=t)  # noqa: E731
b_obs, b_orc, b_mask = z(OBS, t=torch.uint8), z(ORC, t=torch.uint8), z(A, t=torch.bool)
b_act, b_dp, b_learn = z(t=torch.long), z(t=torch.long), z(t=torch.bool)
b_logp, b_val, b_rew, b_done = z(), z(), z(), z()
flat = lambda t: t.reshape(-1, *t.shape[2:])  # noqa: E731
fit = lambda v, y: 1 - (v - y).square().mean() / (y.var() + 1e-8)  # noqa: E731


@torch.no_grad()
def act(o, m, theirs):
    """→ 選んだ手と、その対数確率（相手のモデルが打つ所は 0）"""
    a, lp = torch.zeros(N, dtype=torch.long), torch.zeros(N)
    many = m.sum(1) > 1
    a[~many] = m[~many].float().argmax(1)  # 手が 1 つしかないなら計算しない
    i = (many & ~theirs).nonzero().squeeze(1)
    if len(i):
        lg = me(o[i], m[i])[0]
        a[i] = draw(lg, gen)
        lp[i] = torch.log_softmax(lg, 1).gather(1, a[i, None]).squeeze(1)
    j = (many & theirs).nonzero().squeeze(1)
    l = j[lg_slot[j]]
    j = j[~lg_slot[j]]
    if len(j):
        a[j] = draw(past(o[j], m[j])[0], gen)
    if len(l):
        a[l] = draw(LG.logits(o[l], m[l], torch.tensor([LG.who(*ar.opp_deck[int(i)]) for i in l])), gen)
    return a, lp, many & ~theirs


def look():
    o = torch.from_numpy(ar.obs.reshape(N, OBS))
    return o, merge(o, torch.from_numpy(ar.mask.reshape(N, A)).bool()), torch.from_numpy(ar.orc.reshape(N, ORC)), torch.from_numpy(ar.dp.astype(np.int64))


@torch.no_grad()
def rollout():
    games, won = 0, []
    for t in range(T):
        o, m, orc, dp = look()
        a, b_logp[t], b_learn[t] = act(o, m, past_slot & (dp != seat))
        b_obs[t], b_mask[t], b_orc[t], b_dp[t], b_act[t] = o, m, orc, dp, a
        ar.step(a.numpy())
        b_rew[t], b_done[t] = torch.from_numpy(ar.rew), torch.from_numpy(ar.done.astype(np.float32))
        di = np.flatnonzero(ar.done)
        won += [0.5 if ar.rew[i] == 0 else float((ar.rew[i] > 0) == (int(dp[i]) == ar.my_seat[i])) for i in di[ar.past[di]]]
        won_l.extend([0.5 if ar.rew[i] == 0 else float((ar.rew[i] > 0) == (int(dp[i]) == ar.my_seat[i])) for i in di[lg_slot.numpy()[di]]])
        games += len(di)
        ar.redeal(di)
        extra_pp(ar, 0, N)
    b_val[:] = critic(flat(b_obs), flat(b_orc)).view(T, N)
    o, _, orc, nd = look()
    nv, last, adv = critic(o, orc), torch.zeros(N), torch.zeros(T, N)
    for t in reversed(range(T)):  # 手番が相手に移ったら、価値の符号を反転する
        s = torch.where(nd == b_dp[t], C["gamma"], -C["gamma"]) * (1 - b_done[t])
        last = b_rew[t] + s * nv - b_val[t] + 0.95 * s * last
        adv[t], nv, nd = last, b_val[t], b_dp[t]
    return games, adv, won


def learn(adv, lr, ent, policy):
    """方策は advantage の大きい順に keep の割合、価値は全局面から引いた value_only の割合（合法手を渡さない）で学ぶ。"""
    global steps
    obs, orc, mask, act_, lrn, logp, ret = *map(flat, (b_obs, b_orc, b_mask, b_act, b_learn, b_logp)), flat(adv + b_val)
    k, rows, out = max(1, round(N * T / C["batch"])), torch.randperm(N * T, generator=gen), []
    if policy:
        can, fa = lrn.nonzero().squeeze(1), flat(adv)
        g = torch.zeros_like(fa)
        g[can] = (fa[can] - fa[can].mean()) / (fa[can].std() + 1e-8)
        top = can[g[can].abs().topk(max(k, int(len(can) * C["keep"]))).indices]
        tops = top[torch.randperm(len(top), generator=gen)].tensor_split(k)
    for b, idx in enumerate(rows.chunk(k)):
        y = ret[idx]
        vc = critic(obs[idx], orc[idx])
        optc.zero_grad()
        (0.5 * (vc - y).square().mean()).backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        optc.step()
        vc = vc.detach()
        row = [0.0, 0.0, 0.0, float("nan"), float(fit(vc, y))]
        if policy:
            pi, nv = tops[b], max(1, int(len(idx) * C["value_only"]))
            both = torch.cat([pi, idx[:nv]])
            m = mask[both]
            m[len(pi):] = False
            logits, v = fast(obs[both], m)
            v, lp = v[len(pi):], torch.log_softmax(logits[:len(pi)], 1)
            ent_now = -(lp.exp() * lp.clamp(min=-30)).sum(1).mean()
            d = lp.gather(1, act_[pi][:, None]).squeeze(1) - logp[pi]
            e = d.exp()
            gain = torch.min(e * g[pi], e.clamp(1 - C["clip"], 1 + C["clip"]) * g[pi]).mean() * C["keep"]
            loss = -gain - ent * ent_now + 0.25 * (v - 0.5 * (y[:nv] + vc[:nv])).square().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            steps += 1
            for q in opt.param_groups:
                q["lr"] = lr * min(1.0, steps / C["warmup"])
            if torch.isfinite(loss):
                opt.step()
            with torch.no_grad():
                row[:4] = float(ent_now), float(((e - 1) - d).mean()), float(((e - 1).abs() > C["clip"]).float().mean()), float(fit(v, y[:nv]))
        out.append(row)
    if policy:
        me.reload()
    return np.array(out).mean(0)


# ---- 受け渡し（読み書きは裏のスレッドで行い、学習を待たせない）
box, lock = {"new": None}, threading.Lock()


def fetch():
    seen = g_no
    while True:
        try:
            if r := newest(x.root / "global", "g", seen):
                seen = r[0]
                with lock:
                    box["new"] = r
        except Exception as e:  # 共有フォルダの一時的な失敗で止めない
            log(f"受け取りでつまずきました（続けます）: {type(e).__name__}: {e}")
        time.sleep(4)


def in_back(f, *a, **k):
    def go():
        for i in range(5):
            try:
                return f(*a, **k)
            except OSError as e:
                log(f"書き込みでつまずきました（{i + 1} 回目）: {e}")
                time.sleep(3 * (i + 1))
    threading.Thread(target=go).start()


threading.Thread(target=fetch, daemon=True).start()
seq = max([0, head["used"].get(NAME, 0), *numbered(MINE, "d")])
snap, snap_seq = None, None          # 出した差分を取ったときの重みと、その番号（まだ取り込まれていない）
new_opponent()
log(f"{NAME} 開始：モデル {g_no} 番から。{'AMX' if fasttrunk.LIB.tr_amx() else 'AVX-512'}・{x.threads} スレッド")

# 対局の進み具合をばらけさせる：序盤だけの局面で学び始めないように、少し進めておく
with torch.no_grad():
    for _ in range(C["preroll"]):
        o, m, _, dp = look()
        ar.step(act(o, m, past_slot & (dp != seat))[0].numpy())
        ar.redeal(np.flatnonzero(ar.done))
        extra_pp(ar, 0, N)

t0 = t_log = t_out = time.time()
out_n = out_g = total = n_log = u_log = upd = 0
won_l = []
won, stat, tr, tl = [], np.zeros(5), 0.0, 0.0
while True:
    with lock:
        new, box["new"] = box["new"], None
    if new:
        n, h, G = new
        now = pack(net, critic)
        if snap_seq is not None and h["used"].get(NAME, 0) >= snap_seq:
            more, snap_seq = now - snap, None
        else:
            more = now - base
            if snap_seq is not None:
                snap = G + (snap - base)
        unpack(G + more, net, critic)
        me.reload()
        g_no, head, base = n, h, G
    if (head.get("done") or (x.minutes and time.time() - t0 > 60 * x.minutes)):
        break
    if snap_seq is None and time.time() - t_out > C["round_sec"] and out_n:
        now = pack(net, critic)
        if torch.isfinite(now).all():
            seq += 1
            snap, snap_seq = now, seq
            in_back(write_bin, MINE / f"d{seq:06d}.bin", (now - base) * SCALE, True, worker=NAME, seq=seq, base=g_no, ver=C["ver"], games=out_g, samples=out_n)
        else:
            log("重みが壊れたので、まとめたモデルからやり直します")
            unpack(base, net, critic); me.reload(); opt, optc = optimizers(); steps = 0
        out_n, out_g, t_out = 0, 0, time.time()
    if upd % C["past_updates"] == C["past_updates"] - 1:
        new_opponent()
    done = min(1.0, max(0, head["samples"] - C["critic_samples"]) / (C["goal_samples"] - C["critic_samples"]))
    lr = C["lr_end"] + (C["lr"] - C["lr_end"]) * 0.5 * (1 + math.cos(math.pi * done))
    ta = time.time()
    games, adv, w = rollout()
    tb = time.time()
    policy = head["samples"] >= C["critic_samples"]
    stat += learn(adv, lr, C["ent"] + (C["ent_end"] - C["ent"]) * done, policy)
    tr, tl = tr + tb - ta, tl + time.time() - tb
    upd += 1; u_log += 1
    out_n += N * T; out_g += games; total += N * T; n_log += N * T; won += w
    if upd % 10 == 0:
        libc.malloc_trim(0)
    if time.time() - t_log > 60:
        dt, s = time.time() - t_log, stat / u_log
        row = {"worker": NAME, "amx": bool(fasttrunk.LIB.tr_amx()), "cpu": CPU_NAME, "check": check, "speed": round(n_log / dt), "samples": total, "model": g_no, "policy": policy, "lr": lr, "ent": round(s[0], 4), "kl": round(s[1], 6),
               "clip": round(s[2], 4), "ev": round(s[3], 3), "ev_oracle": round(s[4], 3), "waiting": snap_seq is not None, "vs_past": round(float(np.mean(won)), 3) if won else None, "vs_league": round(float(np.mean(won_l)), 3) if won_l else None, "games_league": len(won_l), "time": time.time()}
        log(f"毎秒 {n_log / dt:.0f} 局面（対局 {tr / dt:.0%}・学習 {tl / dt:.0%}）｜この台 {total / 1e6:.2f}M・全体 {head['samples'] / 1e6:.1f}M｜モデル {g_no}{'' if policy else '（critic だけ）'}"
            f"｜エントロピー {s[0]:.3f} KL {s[1]:.5f} clip {s[2]:.3f} 説明率 {s[3]:.2f}・{s[4]:.2f}｜過去の自分などに {row['vs_past']}（{len(won)} 局）")
        in_back(write_json, MINE / "status.json", row)
        t_log, n_log, u_log, stat, tr, tl, won = time.time(), 0, 0, np.zeros(5), 0.0, 0.0, []
        won_l.clear()
log(f"{NAME} 終了（この台 {total / 1e6:.2f}M 局面）" + ("：終わりの合図" if head.get("done") else ""))
