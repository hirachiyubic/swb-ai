"""デッキごとの専用モデルを先生にして、1 つのモデルに打ち方と形勢判断を写す。

    python -u -B distill.py --teachers list.json --start nm6.pt --out all.pt --minutes 50

list.json は [[focus のファイル名, 先生の .pt], ...]。デッキごとに対局を分け、担当の席の局面だけで学ぶ。
手は、枠の半分は先生、半分は写している途中のモデルが打つ（写したモデルが出会う局面でも、先生の答えを学ぶため）。
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--teachers", type=Path, required=True)
ap.add_argument("--start", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--minutes", type=float, default=50)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--envs", type=int, default=96, help="デッキごとの対局の枠")
ap.add_argument("--horizon", type=int, default=6)
ap.add_argument("--seed", type=int, default=1)
x = ap.parse_args()
from common import *  # noqa: E402,F403
import numpy as np  # noqa: E402
from tokennet import A, OBS, ckpt, merge  # noqa: E402
from train_ppo import Arena  # noqa: E402
from train_token import draw, extra_pp  # noqa: E402

TH = os.cpu_count()
torch.set_num_threads(TH)
load_bundle()
rng, gen = random.Random(x.seed), torch.Generator().manual_seed(x.seed)
torch.manual_seed(x.seed)
rows = json.loads(x.teachers.read_text())
net = net_of(x.start)
fast, me = fasttrunk.FastNet(net), Actor(net, TH)
T = []
for i, (focus, path) in enumerate(rows):
    q = net_of(path)
    ar = Arena(x.envs, TH, make_decks(rng, focus=focus_of(focus)), 0.0, x.seed + i, rng, 0.6)
    extra_pp(ar, 0, x.envs)
    T.append((focus, Actor(q, TH), fasttrunk.FastNet(q), ar))
opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if p.ndim > 1], "weight_decay": 1e-4}, {"params": [p for p in net.parameters() if p.ndim < 2], "weight_decay": 0.0}], lr=x.lr, fused=True)
half = torch.arange(x.envs) % 2 == 0  # この枠の担当の席は、写している途中のモデルが打つ


@torch.no_grad()
def collect(teacher, tv, ar, learn=True):
    """→ 担当の席で手を選ぶ局面の (obs, mask, 先生の対数確率, 先生の形勢)"""
    out = []
    n = x.envs
    for _ in range(x.horizon if learn else 60):
        o = torch.from_numpy(ar.obs.reshape(n, OBS)).clone()
        m = merge(o, torch.from_numpy(ar.mask.reshape(n, A)).bool())
        mine, many = torch.from_numpy(ar.dp.astype(np.int64) == ar.my_seat), m.sum(1) > 1
        a = m.float().argmax(1)
        i = many.nonzero().squeeze(1)
        if len(i):
            lg = teacher(o[i], m[i])[0]
            a[i] = draw(lg, gen)
            k = mine[i]
            s = (k & half[i]).nonzero().squeeze(1)
            if learn and len(s):
                a[i[s]] = draw(me(o[i[s]], m[i[s]])[0], gen)
            if learn and k.any():
                j = i[k]
                out.append((o[j], m[j], torch.log_softmax(lg[k], 1).clone(), tv(o[j], torch.zeros_like(m[j]))[1].clone()))
        ar.step(a.numpy())
        ar.redeal(np.flatnonzero(ar.done))
        extra_pp(ar, 0, n)
    return [torch.cat(c) for c in zip(*out)] if out else None


for _, t, tv, ar in T:
    collect(t, tv, ar, learn=False)
t0 = t_log = time.time()
n = steps = 0
stat = []
while (now := time.time() - t0) < 60 * x.minutes:
    parts = [p for _, t, tv, ar in T if (p := collect(t, tv, ar))]
    o, m, lp, v = (torch.cat(c) for c in zip(*parts))
    n += len(o)
    for idx in torch.randperm(len(o), generator=gen).split(1024):
        k = max(1, len(idx) // 3)
        both = torch.cat([idx, idx[:k]])
        mm = m[both]
        mm[len(idx):] = False
        lg, val = fast(o[both], mm)
        q = torch.log_softmax(lg[:len(idx)], 1)
        ok = m[idx]
        kl = (lp[idx].exp() * (lp[idx].clamp(min=-30) - q.clamp(min=-30))).masked_fill(~ok, 0).sum(1)
        lv = (val[len(idx):] - v[idx[:k]]).square().mean()
        opt.zero_grad()
        (kl.mean() + 0.5 * lv).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        steps += 1
        for g in opt.param_groups:
            g["lr"] = x.lr * min(1, steps / 50) * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * min(1, now / 60 / x.minutes))))
        opt.step()
        stat.append((float(kl.mean()), float(lv), float((q.argmax(1) == lp[idx].argmax(1)).float().mean())))
    me.reload()
    if time.time() - t_log > 60:
        print(time.strftime("[%H:%M:%S]"), f"{now / 60:.0f} 分 {n / 1e6:.2f}M 局面 KL {np.mean([s[0] for s in stat]):.4f} 形勢の差 {np.mean([s[1] for s in stat]):.4f} 同じ手 {np.mean([s[2] for s in stat]):.1%}", flush=True)
        t_log, stat = time.time(), []
        torch.save(ckpt(net, count={"samples": n}), x.out)
torch.save(ckpt(net, count={"samples": n}), x.out)
print("終わり", f"{n / 1e6:.2f}M 局面", flush=True)
