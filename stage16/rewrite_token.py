"""写しの途中の Transformer の「手の選び方」と「形勢判断」の最後の重みを、勾配学習ではなく計算で解いて書き換える。

python -B rewrite_token.py --init init.pt --teacher teacher.bin --out rewrite.pt

1. init.pt の Transformer どうしで打ち、出てきた局面でお手本（全結合）の手の確率と価値を記録する。
2. ポインターの q・k を、お手本の手の確率に一番近くなるように片方ずつ解く（ニュートン法＋共役勾配）。
3. 価値の最後の層 v2 を、お手本の価値に一番近くなるように最小二乗で解く（tanh つきなのでガウス・ニュートン）。
強さ（lam）は、別の種で集めた確認用の局面で選ぶ。ほかの重みには触らない。train_token.py と同じフォルダで動かす。
"""
import argparse
import random

import numpy as np
import torch
import torch.nn.functional as F

import train_token as T
from tokennet import merge


@torch.no_grad()
def collect(net, teacher, seed, keep, n=1024, skip=90):
    """学習側が打った局面を 1 手おきに keep 回ぶん（各 n 局面）集め、最後の層への入力とお手本の答えを返す。"""
    cap = {}
    hooks = [getattr(net, m).register_forward_pre_hook(lambda _, i, m=m: cap.__setitem__(m, i[0].clone())) for m in ("q", "k", "v1")]
    rng, gen = random.Random(seed), torch.Generator().manual_seed(seed)
    ar = T.Arena(n, torch.get_num_threads(), T.make_decks(rng), 0.0, seed, rng)
    out = {k: [] for k in ("g", "a", "v", "v0", "row", "tl", "tv", "n")}
    greedy = torch.arange(n) % 2 == 0  # 半分は一番の手、半分は確率どおり
    for s in range(skip + 2 * keep):
        o, m = ar.views()
        o = torch.from_numpy(o).clone()
        m = merge(o, torch.from_numpy(m).bool())
        use = s >= skip and s % 2 == 0
        with torch.autocast("cpu", torch.bfloat16):
            if use:  # 価値は、合法手を渡さないとき（探索で使う形）にも合わせる
                net(o, m & False, 128)
                v0 = cap["v1"]
            logits = net(o, m, 128)[0]
        if use:
            tl, tv = teacher(o, m)
            row, act = m.nonzero(as_tuple=True)
            base = len(out["g"]) * n
            for k, x in dict(g=cap["q"], a=cap["k"], v=cap["v1"], v0=v0, row=row + base, tl=tl[row, act], tv=tv, n=m.sum(1)).items():
                out[k].append(x)
        ar.step(torch.where(greedy, logits.argmax(1), T.draw(logits, gen)).numpy())
        ar.redeal(np.flatnonzero(ar.done))
    for h in hooks:
        h.remove()
    d = {k: torch.cat(x).float() if k not in ("row", "n") else torch.cat(x) for k, x in out.items()}
    d["w"] = (d["n"] > 1).float()  # 選べる手が 1 つだけの局面は数えない
    d["w"] /= d["w"].sum()
    d["lt"] = log_softmax(d["tl"], d["row"], len(d["n"]))
    d["pt"] = d["lt"].exp()
    return d


def log_softmax(s, row, n):
    top = torch.full((n,), -1e9).scatter_reduce(0, row, s, "amax")
    e = s - top[row]
    return e - torch.zeros(n).index_add(0, row, e.exp()).log()[row]


def lin(x, w):
    return x @ w[:, :-1].T + w[:, -1]


def scores(d, q, k):
    return (lin(d["g"], q)[d["row"]] * lin(d["a"], k)).sum(1) / 16


def check(d, q, k):
    """お手本とのずれ（KL）と、一番の手が同じ割合。"""
    n, row, s = len(d["n"]), d["row"], scores(d, q, k)
    top = lambda x: x == torch.full((n,), -1e9).scatter_reduce(0, row, x, "amax")[row]
    same = torch.zeros(n).index_add(0, row, (top(s) & top(d["tl"])).float()).clamp(max=1)
    kl = (d["w"][row] * d["pt"] * (d["lt"] - log_softmax(s, row, n))).sum()
    return kl.item(), (same * d["w"]).sum().item()


def solve(d, q, k, which, lam, cg=25, outer=2):
    """q か k の片方だけを解く。もう片方を止めると凸な問題になる。lam はもとの重みから離れすぎないための重し。"""
    n, row, w = len(d["n"]), d["row"], d["w"][d["row"]]
    if which == "q":
        x, other, ref = d["g"], lin(d["a"], k) / 16, q
    else:
        x, other, ref = d["a"], lin(d["g"], q)[row] / 16, k
    x = torch.cat([x, torch.ones(len(x), 1)], 1)
    if which == "q":
        fw = lambda v: ((x @ v.T)[row] * other).sum(1)
        bw = lambda r: torch.zeros(n, other.shape[1]).index_add(0, row, r[:, None] * other).T @ x
    else:
        fw = lambda v: ((x @ v.T) * other).sum(1)
        bw = lambda r: (r[:, None] * other).T @ x
    cur = ref.clone()
    for _ in range(outer):
        p = log_softmax(fw(cur), row, n).exp()

        def hess(v):
            u = fw(v)
            return bw(w * p * (u - torch.zeros(n).index_add(0, row, p * u)[row])) + lam * v

        r = -(bw(w * (p - d["pt"])) + lam * (cur - ref))
        step, z, rr = torch.zeros_like(cur), r.clone(), (r * r).sum()
        for _ in range(cg):
            h = hess(z)
            a = rr / (z * h).sum()
            step += a * z
            r = r - a * h
            new = (r * r).sum()
            z, rr = r + new / rr * z, new
        cur = cur + step
    return cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--bundle", default="bundle.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fit", type=int, default=120, help="解くのに使う局面（×1,024）")
    ap.add_argument("--hold", type=int, default=30, help="確認に使う局面（×1,024）")
    ap.add_argument("--lam", type=float, nargs="+", default=[1e-4], help="q・k の重しの候補（1e-5・1e-6 でも結果はほぼ同じだった）")
    x = ap.parse_args()
    T.sc.load_bundle(x.bundle)
    ck = torch.load(x.init, map_location="cpu", weights_only=False)
    net, teacher, sd = T.load(ck).eval(), T.Fc(x.teacher, torch.device("cpu")), ck["model"]
    fit, hold = collect(net, teacher, 555, x.fit), collect(net, teacher, 777, x.hold)
    get = lambda m: torch.cat([sd[f"{m}.weight"], sd[f"{m}.bias"][:, None]], 1).float()

    q0, k0 = get("q"), get("k")
    print("手の選び方 前  KL %.4f  同じ手 %.4f" % check(hold, q0, k0), flush=True)
    best = (check(hold, q0, k0)[0], q0, k0)
    for lam in x.lam:
        q, k = q0, k0
        for _ in range(2):
            q = solve(fit, q, k, "q", lam)
            k = solve(fit, q, k, "k", lam)
            kl, same = check(hold, q, k)
            print(f"  lam {lam:g}  KL {kl:.4f}  同じ手 {same:.4f}", flush=True)
            if kl < best[0]:
                best = (kl, q, k)

    v0 = get("v2")[0]
    phi = lambda h: torch.cat([F.gelu(h @ sd["v1.weight"].T + sd["v1.bias"]), torch.ones(len(h), 1)], 1)
    p, y = torch.cat([phi(fit["v"]), phi(fit["v0"])]), fit["tv"].repeat(2)
    ph = [phi(hold["v"]), phi(hold["v0"])]
    r2 = lambda w: [(1 - (torch.tanh(h @ w) - hold["tv"]).square().mean() / hold["tv"].var()).item() for h in ph]
    print("形勢判断 前  説明率（手あり・なし）", r2(v0))
    top = (sum(r2(v0)), v0)
    for lam in (1e-3, 1e-4, 1e-5, 1e-6):
        w = v0.clone()
        for _ in range(6):
            v = torch.tanh(p @ w)
            j = p * (1 - v * v)[:, None]
            a = j.T @ j / len(p) + lam * torch.eye(len(w))
            w = w - torch.linalg.solve(a.double(), (j.T @ (v - y) / len(p) + lam * (w - v0)).double()).float()
        print(f"  lam {lam:g}", r2(w))
        if sum(r2(w)) > top[0]:
            top = (sum(r2(w)), w)

    new = dict(sd)
    for m, w in (("q", best[1]), ("k", best[2]), ("v2", top[1][None])):
        new[f"{m}.weight"], new[f"{m}.bias"] = w[:, :-1].clone(), w[:, -1].clone()
    torch.save({**ck, "model": new}, x.out)


if __name__ == "__main__":
    main()
