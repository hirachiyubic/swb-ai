"""作業役：自己対戦 PPO を回し、数分ごとに重みの差分を出して、まとめ役が平均したモデルを受け取る。

学習の中身は段階14（train_ppo.py）と同じ：勝敗だけの報酬、隠れた情報を見る価値ネット、UPGO、脅威の予測、過去の自分 20%（PFSP）。
受け渡しを待つ間も止まらず学習を続ける。新しいモデル G が来たら「G + 差分を出したあとに自分が進んだ分」から続ける。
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
ap.add_argument("--local", type=Path, required=True, help="このマシンの作業フォルダ（最適化の状態を置く）")
ap.add_argument("--threads", type=int, default=os.cpu_count())
ap.add_argument("--max-minutes", type=float, default=0)
ap.add_argument("--warm", type=int, default=0, help="準備用：この更新回数だけ、方策を動かさず隠れた情報を見る価値ネットを学び、--warm-out に書いて終える")
ap.add_argument("--warm-out", type=Path)
ap.add_argument("--final", type=Path, help="準備用：終えるときの重みを書き出す")
x = ap.parse_args()
os.environ.setdefault("OMP_NUM_THREADS", str(x.threads))
os.environ.setdefault("GOMP_SPINCOUNT", "1000")  # 計算待ちの空回りが、対局のスレッドの邪魔をしないように

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import amxnet as ax  # noqa: E402
import swb_core as sc  # noqa: E402
from fastnet import A, OBS, ORC, Leaves, Policy, Space, by_slots, prep, train_forward  # noqa: E402
from plus import THREAT_FIELDS, Pfsp, threat_target, upgo_advantage  # noqa: E402
from share import newest, numbered, read_bin, read_json, write_bin, write_json  # noqa: E402
from train_ppo import Arena, Decks, masked  # noqa: E402

torch.set_num_threads(x.threads)
sc.load_bundle(str(HERE / "bundle.json"))
C = read_json(x.root / "config.json")
if C is None:
    raise SystemExit("config.json がまだありません")
NAME, MINE = f"w{x.worker:02d}", x.root / "work" / f"w{x.worker:02d}"
x.local.mkdir(parents=True, exist_ok=True)
base = torch.load(HERE / "space.pt", weights_only=False)
sp = Space(base["args"], base["features"])


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ---------------------------------------------------------------- 始める所
g_no, g_head, G = newest(x.root / "global", "g")
theta = G.clone()
leaves = Leaves(sp, theta)
opt = torch.optim.AdamW([theta], lr=C["lr"], weight_decay=1e-4, fused=True)
seq = max([0, *numbered(MINE, "d"), g_head["used"].get(NAME, 0)])  # 自分が最後に出した差分の番号
steps, my_games, pf = 0, 0, None
st = x.local / "opt.pt"
if st.exists():
    try:
        s = torch.load(st, weights_only=False)
        if s["root"] == str(x.root) and s["steps"]:
            opt.load_state_dict(s["opt"]); steps, my_games, pf = s["steps"], s["games"], s["pfsp"]
    except Exception as e:
        log(f"最適化の状態が読めないので新しく作ります（{type(e).__name__}）")
seed = x.worker * 100_000 + int(time.time()) % 90_000
rng = random.Random(seed)
gen = torch.Generator().manual_seed(seed)
torch.manual_seed(seed)
decks = Decks(HERE / "decks15.json", "", "uniform", 200.0, rng, HERE / "decks15.json")
decks.weights = decks.my_weights  # 相手の席も、7 クラスを同じ割合で配る


class Seats(Arena):
    """先攻・後攻と、席ごとのクラスを覚える。過去の自分と戦う枠だけ、自分が後攻になる割合を second_frac にする（今の自分どうしは両方の席を学ぶので、いつも半々）。"""

    def __init__(self, *a, **k):
        self.cls = np.zeros((a[0], 2), np.int64)
        super().__init__(*a, **k)

    def _new_pair(self, i):
        p = super()._new_pair(i)
        self.cls[i] = p[1], p[3]
        return p

    def _seeds_for(self, idx):
        past = [i for i in idx if self.past[i]]
        hard = dict(zip(past, super()._seeds_for(past)))
        easy = iter(self._seeds(len(idx) - len(past)))
        return [hard[i] if i in hard else next(easy) for i in idx]


arena = Seats(C["envs"], x.threads, decks, C["past_frac"], seed, rng, C.get("second_frac", 0.6))
tally = np.zeros((3, 2, 8, 2))  # [自己対戦・過去の自分・上位をまねた相手][先攻・後攻][クラス][勝ち数・局数]
pfsp = Pfsp(1.0, rng, pf)
N, T = C["envs"], C["horizon"]
log(f"{NAME} 開始：モデル {g_no} 番（通算 {g_head['games'] / 1e6:.2f}M 局）から。自分の通算 {my_games:,} 局")

# ---------------------------------------------------------------- 受け渡し（裏のスレッドで読み書き）
box = {"new": None, "stop": False}
box_lock = threading.Lock()


def fetch_loop():
    seen = g_no
    while not box["stop"]:
        try:
            r = newest(x.root / "global", "g", seen)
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
snap, snap_seq = G, None   # snap = 最後に差分を出した時点の重み（まだ出していなければ、受け取った G）
base_vec = G               # 差分を測る元
games_out, last_out = 0, time.time() - rng.random() * 30

past, past_name, past_at = None, "", -1


STYLE = sorted(HERE.glob("style*.bin"))  # 上位の棋譜をまねたモデル（相手役だけ。学習はしない）


def pick_past():
    if STYLE and rng.random() < C.get("style_frac", 0.0):
        f = rng.choice(STYLE)
        return Policy(sp, read_bin(f)[1]), f.stem
    files = numbered(x.root / "pool", "p")
    for _ in range(5):
        f = pfsp.pick([files[k] for k in sorted(files)])
        r = read_bin(f)
        if r:
            return Policy(sp, r[1]), f.stem
    raise SystemExit("過去のモデルが読めません")


b_x, b_r, b_tok = torch.zeros(T, N, OBS, dtype=torch.uint8), torch.zeros(T, N, ORC, dtype=torch.uint8), torch.zeros(T, N, len(sp.low_all), dtype=torch.int16)
b_threat = torch.zeros(T, N, len(THREAT_FIELDS))
b_mask, b_learn, b_vonly = (torch.zeros(T, N, *s, dtype=torch.bool) for s in ((A,), (), ()))
b_act, b_dp = torch.zeros(T, N, dtype=torch.long), torch.zeros(T, N, dtype=torch.long)
b_logp, b_val, b_rew, b_done = (torch.zeros(T, N) for _ in range(4))
flat = lambda t: t.reshape(-1, *t.shape[2:])  # noqa: E731
past_slot, seat_np = torch.from_numpy(arena.past), arena.my_seat


def sample(lg):
    u = torch.rand(lg.shape, generator=gen).clamp_(1e-20, 1.0)
    return (lg - torch.log(-torch.log(u))).argmax(1)


def choose(logits, mask):
    """打てる手から 1 手選ぶ。(手, その対数確率)"""
    if ax.OK:
        return ax.pick(logits, mask, gen)
    lg = masked(logits, mask)
    a = sample(lg)
    return a, torch.log_softmax(lg, 1).gather(1, a[:, None]).squeeze(1)


def rollout(pol):
    global my_games
    games, w, k = 0, 0.0, 0
    with torch.inference_mode():
        for t in range(T):
            o, m = arena.views()
            orc = torch.from_numpy(arena.orc.reshape(N, ORC))
            b_mask[t], b_threat[t] = torch.from_numpy(m).bool(), threat_target(orc)
            b_x[t], b_tok[t], b_r[t] = prep(sp, torch.from_numpy(o), orc)
            dp = torch.from_numpy(arena.dp.astype(np.int64))
            logits, _, vc = pol(b_x[t], b_tok[t], b_r[t])
            a, b_logp[t] = choose(logits, b_mask[t])
            theirs = past_slot & (dp != torch.from_numpy(seat_np))
            if theirs.any():
                i = theirs.nonzero().squeeze(1)
                a[i] = choose(past(b_x[t][i], b_tok[t][i])[0], b_mask[t][i])[0]
            b_act[t], b_dp[t], b_val[t] = a, dp, vc
            b_learn[t], b_vonly[t] = ~theirs & (b_mask[t].sum(1) > 1), theirs
            acting = arena.dp.astype(np.int64)
            arena.step(a.numpy())
            b_rew[t], b_done[t] = torch.from_numpy(arena.rew), torch.from_numpy(arena.done.astype(np.float32))
            di = np.flatnonzero(arena.done)
            for i in di:
                r, s = arena.rew[i], int(seat_np[i])
                won = 0.5 if r == 0 else float((r > 0) == (acting[i] == s))
                kind = 0 if not arena.past[i] else 2 if past_name.startswith("style") else 1
                late = int(arena.second[i])
                tally[kind, late, arena.cls[i, s]] += won, 1
                if kind == 0:  # 自己対戦は、相手の席から見た結果も数える
                    tally[0, 1 - late, arena.cls[i, 1 - s]] += 1 - won, 1
            for i in di[arena.past[di]]:
                r = arena.rew[i]
                w += 0.5 if r == 0 else float((r > 0) == (acting[i] == seat_np[i]))
                k += 1
            games += len(di)
            arena.redeal(di)
        v_next = pol(*prep(sp, torch.from_numpy(arena.views()[0]), torch.from_numpy(arena.orc.reshape(N, ORC))))[2]
        dp_next = torch.from_numpy(arena.dp.astype(np.int64))
        gam, lam = 0.999, 0.95
        adv, last = torch.zeros(T, N), torch.zeros(N)
        for t in reversed(range(T)):
            nv, nd = (v_next, dp_next) if t == T - 1 else (b_val[t + 1], b_dp[t + 1])
            s = torch.where(nd == b_dp[t], gam, -gam) * (1 - b_done[t])
            last = b_rew[t] + s * nv - b_val[t] + lam * s * last
            adv[t] = last
        up = upgo_advantage(b_rew, b_done, b_val, b_dp, v_next, dp_next, gam)
    pfsp.record(past_name, w, k)
    my_games += games
    return games, adv.clone(), up.clone()


def norm(a):
    return (a - a.mean()) / (a.std() + 1e-8)


def learn(adv, up, ent_coef, lr):
    global steps
    ret = flat(adv + b_val)
    fx, ft, fr, fth, fm, fa, fl, fp, fadv, fup = map(flat, (b_x, b_tok, b_r, b_threat, b_mask, b_act, b_learn, b_logp, adv, up))
    sel = (fl | flat(b_vonly)).nonzero().squeeze(1)
    sel = sel[torch.randperm(len(sel))]
    n = max(1, round(len(sel) / C["minibatch"]))
    out = np.zeros(5)
    for idx in sel.chunk(n):
        idx = by_slots(sp, ft, idx)
        theta.grad.zero_()
        logits, v, vc, aux = train_forward(sp, leaves.v, fx, ft, fr, idx)
        pi = fl[idx]
        p = idx[pi]
        lp_all = torch.log_softmax(masked(logits[pi], fm[p]), 1)
        logr = lp_all.gather(1, fa[p][:, None]).squeeze(1) - fp[p]
        ratio = logr.exp()
        cl = ratio.clamp(1 - C["clip"], 1 + C["clip"])
        ga, gu = norm(fadv[p]), norm(fup[p])
        pg = -torch.min(ratio * ga, cl * ga).mean() - C["upgo"] * torch.min(ratio * gu, cl * gu).mean()
        ent = -(lp_all.exp() * lp_all.clamp(min=-30)).sum(1).mean()
        y = ret[idx]
        lc = (vc - y).square().mean()
        d = C["value_distill"]
        lv = (v - ((1 - d) * y + d * vc.detach())).square().mean()
        la = (aux - fth[idx]).square().mean()
        (0.5 * (lv + lc) + C["threat_aux"] * la + pg - ent_coef * ent).backward()
        g = theta.grad
        if x.warm:
            theta.grad[:sp.n_net] = 0
        for part in (g[:sp.n_net], g[sp.n_net:]):
            part.mul_(min(1.0, 1.0 / (float(part.norm()) + 1e-6)))
        steps += 1
        keep = theta[:sp.n_net].clone() if x.warm else None
        for q in opt.param_groups:
            q["lr"] = lr * min(1.0, steps / C["warmup"])
        opt.step()
        if x.warm:
            theta[:sp.n_net] = keep
        with torch.no_grad():
            out += [ent.item(), ((ratio - 1) - logr).mean().item(), ((ratio - 1).abs() > C["clip"]).float().mean().item(), 1 - lc.item() / (y.var().item() + 1e-8), 1]
    return out[:4] / out[4]


t0 = t_log = time.time()
g_log, upd, tr, tl, stat = 0, 0, 0.0, 0.0, np.zeros(4)
while True:
    # ---- 新しいモデルを受け取る
    with box_lock:
        new, box["new"] = box["new"], None
    if new:
        n, head, G2 = new
        took = snap_seq is not None and head["used"].get(NAME, 0) >= snap_seq
        # 出した差分が入っていれば、そのあと進んだ分だけを足す。まだなら、元のモデルから進んだ分を全部残す
        with torch.no_grad():
            if took:
                theta.copy_(G2 + (theta - snap))
                snap_seq = None
            else:
                theta.copy_(G2 + (theta - base_vec))
                if snap_seq is not None:
                    snap = G2 + (snap - base_vec)
        base_vec = G2
        g_no, g_head = n, head
        new_c = read_json(x.root / "config.json")  # 学習率・目標の局数などは、途中で変えても効く（同時対戦数などの形は開始時のまま）
        if new_c:
            C.update({k: v for k, v in new_c.items() if k not in ("envs", "horizon")})
    if g_head.get("done"):
        log(f"終わりの合図を受け取りました（通算 {g_head['games'] / 1e6:.2f}M 局）")
        write_json(x.local / "state.json", {"done": True})
        break
    if x.max_minutes and time.time() - t0 > 60 * x.max_minutes:
        break
    # ---- 差分を出す（前の差分がまとまるまでは出さない）
    if x.warm and upd >= x.warm:
        write_bin(x.warm_out, theta, False, games=0, used={}, seen={})
        break
    if not x.warm and snap_seq is None and time.time() - last_out > C["round_sec"] and games_out:
        delta = theta - base_vec
        if not torch.isfinite(delta).all():
            log("重みが壊れたので、まとめたモデルからやり直します")
            theta.copy_(base_vec); opt = torch.optim.AdamW([theta], lr=C["lr"], weight_decay=1e-4, fused=True); steps = 0; games_out = 0
            continue
        seq += 1
        snap, snap_seq = theta.clone(), seq
        in_back(write_bin, MINE / f"d{seq:05d}.bin", delta, True, worker=NAME, seq=seq, base=g_no, games=games_out)
        games_out, last_out = 0, time.time()
        torch.save({"root": str(x.root), "opt": opt.state_dict(), "steps": steps, "games": my_games, "pfsp": pfsp.stats}, str(st) + ".tmp")
        os.replace(str(st) + ".tmp", st)
    # ---- 対局と学習
    if upd % C["opp_refresh"] == 0:
        past, past_name = pick_past()
    rest = max(0.0, 1 - g_head["games"] / C["goal_games"])
    ta = time.time()
    n, adv, up = rollout(Policy(sp, theta, True))
    tb = time.time()
    stat += learn(adv, up, C["ent_end"] + (C["ent"] - C["ent_end"]) * rest, C["lr_end"] + (C["lr"] - C["lr_end"]) * rest)
    tr += tb - ta; tl += time.time() - tb
    upd += 1; games_out += n; g_log += n
    if time.time() - t_log > 60:
        k, dt = max(1, upd - (getattr(log, "u", 0))), time.time() - t_log
        log.u = upd
        s = stat / k
        row = {"worker": NAME, "speed": round(g_log / dt, 1), "games": my_games, "model": g_no, "total": g_head["games"], "steps": steps, "ent": round(s[0], 3),
               "kl": round(s[1], 5), "clip": round(s[2], 3), "ev": round(s[3], 3), "waiting": snap_seq is not None, "tally": tally.round(1).tolist(), "time": time.time()}
        log(f"{row['speed']:.0f} 局/秒（対局 {tr / dt:.0%}・学習 {tl / dt:.0%}）｜自分 {my_games:,} 局｜モデル {g_no} 番・全体 {g_head['games'] / 1e6:.2f}M 局｜"
            f"エントロピー {s[0]:.3f}・KL {s[1]:.4f}・clip {s[2]:.2f}・価値の説明率 {s[3]:.2f}")
        with np.errstate(all="ignore"):
            r = tally[..., 0].sum(2) / tally[..., 1].sum(2)
        log(f"勝率（先攻/後攻） 自己対戦 {r[0, 0]:.0%}/{r[0, 1]:.0%}・過去の自分に {r[1, 0]:.0%}/{r[1, 1]:.0%}・上位をまねた相手に {r[2, 0]:.0%}/{r[2, 1]:.0%}")
        write_json(x.local / "state.json", row)
        in_back(write_json, MINE / "status.json", row)
        t_log, g_log, tr, tl, stat = time.time(), 0, 0.0, 0.0, np.zeros(4)
box["stop"] = True
if x.final:
    write_bin(x.final, theta, False, games=my_games, used={}, seen={})
