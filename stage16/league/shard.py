"""測定の分担分。学習の前と後のモデルを、同じ種で、汎用の相手（v4）と練習相手の集まりの両方に当てる。
    python -B shard.py --job RUN/measure/job.json --worker 3"""
import argparse, json, os, random, time
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--job", type=Path, required=True)
ap.add_argument("--worker", type=int, required=True)
x = ap.parse_args()
from common import *  # noqa: E402,F403
import numpy as np  # noqa: E402
from tokennet import merge  # noqa: E402
from share import write_json  # noqa: E402

TH = os.cpu_count()
torch.set_num_threads(TH)
load_bundle()
J = json.loads(x.job.read_text())
watch_decks(Arena)


def match(me, op, decks, games, seed):
    """op は (観察, 合法手, 枠の番号) → 点数。→ [[勝ち, 後攻, 相手の名前], …]"""
    rng, n = random.Random(seed), min(512, games)
    ar = Arena(n, TH, decks(rng), 0.0, seed, rng)
    order, started, res = np.arange(n), n, [None] * games
    while any(r is None for r in res):
        o, m = ar.views()
        o, m = torch.from_numpy(o), torch.from_numpy(m).bool()
        act, dp = np.zeros(n, np.int64), ar.dp.astype(np.int64)
        i = np.flatnonzero(dp == ar.my_seat)
        if len(i):
            t = torch.from_numpy(i); act[i] = me(o[t], merge(o[t], m[t]))[0].argmax(1).numpy()
        i = np.flatnonzero(dp != ar.my_seat)
        if len(i):
            t = torch.from_numpy(i); act[i] = op(o[t], merge(o[t], m[t]), i, ar).argmax(1).numpy()
        ar.step(act)
        di = np.flatnonzero(ar.done)
        for i in di:
            if order[i] < games:
                res[order[i]] = [0.5 if ar.rew[i] == 0 else float((ar.rew[i] > 0) == (dp[i] == ar.my_seat[i])), int(ar.second[i]), ar.opp_deck[int(i)]]
            order[i], started = started, started + 1
        ar.redeal(di)
    return res


v4, lg, F = Actor(net_of(HERE / "v4.pt"), TH), League(J["league"], TH), focus_of(J["focus"])
G, seed, out, t0 = J["games"], 990001 + 1000 * x.worker, {}, time.time()


def only_league(rng):
    d = make_decks(rng, ["ranked"], focus=F)
    return add_league(d, [{**m, "w": 1} for m in J["league"]], 1.0)


for name, f in J["models"].items():
    me = Actor(net_of(f), TH)
    a = match(me, lambda o, m, i, ar: v4(o, m)[0], lambda rng: make_decks(rng, ["ranked"], focus=F), G, seed)
    b = match(me, lambda o, m, i, ar: lg.logits(o, m, torch.tensor([lg.who(*ar.opp_deck[int(k)]) for k in i])), only_league, G, seed + 7)
    ex = {}
    for j, (nm, g) in enumerate(J.get("extra", {}).items()):  # 決まったデッキだけ、試合を足してくわしく測る
        c = match(me, lambda o, m, i, ar: lg.logits(o, m, torch.tensor([lg.who(*ar.opp_deck[int(k)]) for k in i])), lambda rng: add_league(make_decks(rng, ["ranked"], focus=F), [{**m, "w": 1} for m in J["league"] if m["name"] == nm], 1.0), g, seed + 101 + j)
        ex[nm] = [sum(z[0] for z in c), len(c)]
    s = lambda r, k: [sum(z[0] for z in r if z[1] == k), sum(z[1] == k for z in r)]  # noqa: E731
    by = {}
    for w, _, dk in b:
        q = by.setdefault(J["league"][lg.who(*dk)]["name"], [0, 0]); q[0] += w; q[1] += 1
    out[name] = {"v4": [s(a, 0), s(a, 1)], "league": [s(b, 0), s(b, 1)], "by": by, "extra": ex}
write_json(x.job.parent / f"w{x.worker:02d}.json", {**out, "sec": round(time.time() - t0)})
print("測定", round(time.time() - t0), "秒", flush=True)
