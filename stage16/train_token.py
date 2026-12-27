"""段階16：1 位と同じ作りの Transformer（tokennet.py）を、写し → 自己対戦 PPO で鍛える。GPU でも CPU でも動く。

    python -B train_token.py --out RUN [--minutes 300] [--distill-samples 40e6]

1. 写し：いまの全結合モデル（--teacher）の手の確率と形勢判断を写す。はじめは全結合が打ち、だんだん Transformer が打つ。
2. PPO：両方の席に 172 種のデッキをクラス均等で配る自己対戦。報酬は勝敗だけ。設定は 1 位と同じ
   （clip 0.2・λ 0.95・AdamW・ウォームアップ 500・1 周）だが、割引はしない（γ 1）。相手の 2 割は過去のモデル。
   方策は advantage の大きい 4 割の局面だけで学び、対局を進める間に次の手を計算する（どちらも速さのため。README の「L4 向け」）。
   GAE の価値は、隠れた情報を見る価値ネット（段階15 と同じ全結合。学習のときだけ使う）。

RUN/last.pt があれば続きから。なければ --start（別の学習の last.pt か policy.pt）から新しい学習として始め、元のフォルダには書き込まない。
学習率と、新しい手を試す強さは、--minutes（この学習の合計時間）の終わりに向けて下げる。
RUN/policy.pt が使うモデル（学習中の重みをならした平均）、RUN/policy_raw.pt がならす前、RUN/log.jsonl が記録、RUN/eval.jsonl が強さ。
"""
import argparse
import contextlib
import ctypes
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("GOMP_SPINCOUNT", "1000")
for k in ("ONEDNN_PRIMITIVE_CACHE_CAPACITY", "LRU_CACHE_CAPACITY"):  # CPU：形ごとに残る計算の下ごしらえを、ため込まない
    os.environ.setdefault(k, "32")
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "stage15"):
    if p.exists():
        sys.path.insert(0, str(p))
S15 = HERE if (HERE / "feats.py").exists() else HERE.parent / "stage15"
import swb_core as sc  # noqa: E402
import feats  # noqa: E402
import fastnet as fn  # noqa: E402
from card_net import load_card  # noqa: E402
from plus import OracleCritic, Pfsp  # noqa: E402
from share import read_bin  # noqa: E402
from tokennet import A, NEG, OBS, TokenNet, ckpt, load, merge  # noqa: E402
from train_ppo import Arena, Decks, atomic_save  # noqa: E402

ORC = 256
CLASSES = ("エルフ", "ロイヤル", "ウィッチ", "ドラゴン", "ナイトメア", "ビショップ", "ネメシス")


class Fc:
    """全結合のモデル（段階15）。重みはまとめた .bin から。critic つきなら、隠れた情報を見る価値も出す。"""

    def __init__(self, path, dev, critic=False):
        s = torch.load(S15 / "space.pt", weights_only=False)
        sp = fn.Space(s["args"], s["features"])
        path = Path(path)
        if path.suffix == ".bin":
            vec = read_bin(path)[1]
        else:
            vec = sp.pack(torch.load(path, map_location="cpu", weights_only=False)["model"])
        self.sp, self.dev, self.critic_sd = sp, dev, None
        if critic:
            v = sp.views(vec)
            w = torch.empty_like(v["critic.net.0.weight"]); w[:, sp.perm["critic.net.0.weight"]] = v["critic.net.0.weight"]
            # 段階15 の並びは 隠れた情報・観察 ではなく 観察・隠れた情報（plus.py と同じ）
            self.critic_sd = {k[7:]: (w if k == "critic.net.0.weight" else t).clone() for k, t in v.items() if k.startswith("critic.")}
        if dev.type == "cpu":
            self.pol = fn.Policy(sp, vec)
        else:
            self.net = load_card(sp.ckpt(vec)).to(dev).eval()

    @torch.no_grad()
    def __call__(self, obs, mask):
        if self.dev.type == "cpu":
            x, tok, _ = fn.prep(self.sp, obs)
            lg, v, _ = self.pol(x, tok)
        else:
            lg, v = self.net(obs.float())
        return lg.float().clone().masked_fill(~mask, NEG), v.float().clone()


class Tok:
    def __init__(self, net, dev, amp, chunk):
        self.net, self.dev, self.amp, self.chunk = net, dev, amp, chunk

    @torch.no_grad()
    def __call__(self, obs, mask):
        with self.amp():
            return self.net(obs, mask, self.chunk)


class Critic(torch.nn.Module):
    """隠れた情報を見る価値。"""

    def __init__(self, sd=None):
        super().__init__()
        self.m = OracleCritic(1024, 512, OBS + feats.N)
        if sd:
            self.m.load_state_dict(sd)

    def forward(self, obs, orc):
        e = feats.extra(obs) if obs.device.type == "cpu" else feats.extra(obs.float()) * 255  # uint8 の道は 0/51、float の道は 0/0.2。どちらも 255 で割る前の大きさにそろえる
        return self.m(torch.cat([obs.float(), e.float()], 1), orc)


def critic_of(sd, dev):
    return Critic(sd).to(dev)


def draw(lg, gen):
    u = torch.rand(lg.shape, device=lg.device, generator=gen).clamp_(1e-20, 1.0)
    return (lg - torch.log(-torch.log(u))).argmax(1)


def make_decks(rng, kinds=None, file="decks15.json", focus=None):
    """デッキの配り方。focus（focus_nightmare.json の中身）を渡すと、自分の席はいつもその 40 枚になり、
    相手の席は、半分がランクマで実際に当たったデッキ（当たった回数の割合）、半分がクラス均等の一覧になる。"""
    rows = json.loads((S15 / file).read_text())["decks"]
    if kinds:
        rows = [d for d in rows if d.get("kind") in kinds]
    tmp = Path(f"/tmp/decks_{os.getpid()}.json")
    tmp.write_text(json.dumps({"decks": rows}))
    d = Decks(tmp, "", "uniform", 200.0, rng, tmp)
    d.weights = d.my_weights
    tmp.unlink()
    if focus:
        seen = [((o["card_ids"], o["class_id"], "ranked", CLASSES[o["class_id"] - 1], 0), o["seen"]) for o in focus["opponents"]]
        k = sum(n for _, n in seen)
        d.weights = [0.5 * w for w in d.weights] + [0.5 * n / k for _, n in seen]
        d.pool = d.pool + [o for o, _ in seen]
        d.my_pool, d._me = [], (focus["card_ids"], focus["class_id"], "focus", CLASSES[focus["class_id"] - 1], 0)
    return d


def extra_pp(ar, lo, hi):
    """Arena.extra_pp_rule（後攻のエクストラPPを本番と同じ使い方だけにする）を、枠 [lo, hi) だけにかける。"""
    Arena.extra_pp_rule(SimpleNamespace(n=hi - lo, obs=ar.obs[lo * OBS:hi * OBS], mask=ar.mask[lo * A:hi * A], env=SimpleNamespace(game=lambda i: ar.env.game(lo + i))))


def duel(a, b, dev, games=2000, seed=4242, threads=os.cpu_count(), focus=None):
    """a の勝率（Greedy、先読みなし、上位デッキをクラス均等）。同じ種で a と b を入れ替えて半分ずつ打つ。始めた順に games 局を最後まで数える。
    focus を渡すと、a がいつもその 40 枚を持ち、b がランクマの相手のデッキを持つ（入れ替えない）。相手のクラス別の勝率も返す。"""
    res, late, cls = [], [], []
    for me, op in ((a, b),) if focus else ((a, b), (b, a)):
        rng, half = random.Random(seed), games if focus else games // 2
        n = min(1024, half)
        ar = Arena(n, threads, make_decks(rng, ["ranked"], focus=focus), 0.0, seed, rng)
        order, started, r, l, k = np.arange(n), n, np.full(half, np.nan), np.zeros(half, bool), np.zeros(half, int)
        while np.isnan(r).any():
            o, m = ar.views()
            o, m = torch.from_numpy(o).to(dev), torch.from_numpy(m).to(dev).bool()
            act, dp = np.zeros(n, np.int64), ar.dp.astype(np.int64)
            for p, who in ((me, dp == ar.my_seat), (op, dp != ar.my_seat)):
                i = np.flatnonzero(who)
                if len(i):
                    t = torch.from_numpy(i).to(dev)
                    act[i] = p(o[t], merge(o[t], m[t]))[0].argmax(1).cpu().numpy()
            ar.step(act)
            di = np.flatnonzero(ar.done)
            for i in di:
                if order[i] < half:
                    w = 0.5 if ar.rew[i] == 0 else float((ar.rew[i] > 0) == (dp[i] == ar.my_seat[i]))
                    r[order[i]], l[order[i]], k[order[i]] = w, ar.second[i], ar.opp_class[i]
                order[i], started = started, started + 1
            ar.redeal(di)
        res.append(r); late.append(l); cls.append(k)
    if focus:
        r, l = res[0], late[0]
        by = {"by_class": {CLASSES[c - 1]: [round(float(r[cls[0] == c].mean()), 4), int((cls[0] == c).sum())] for c in sorted(set(cls[0].tolist()))}}
    else:
        r, l, by = np.concatenate([res[0], 1 - res[1]]), np.concatenate([late[0], ~late[1]]), {}
    return {**by, "win": float(r.mean()), "se": float(r.std() / len(r) ** 0.5), "first": float(r[~l].mean()), "second": float(r[l].mean()), "eval_games": len(r)}


def main():
    cuda = torch.cuda.is_available()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--teacher", type=Path, default=HERE / "teacher.bin", help="写す元（段階15 の受け渡し .bin）")
    ap.add_argument("--start", type=Path, nargs="*", default=[], help="Transformer の policy.pt か、学習の状態を丸ごと持つ last.pt から始める（写しの途中でも、PPO でも）。--focus のとき 2 つ以上渡すと、その 40 枚で一番強いものを選ぶ")
    ap.add_argument("--focus", type=Path, help="自分の席を 40 枚に固定して鍛える（focus_nightmare.json）")
    ap.add_argument("--rival", type=Path, help="--focus の強さの測定で、相手のデッキを打たせるモデル（policy.pt）。学習の間は変えない")
    ap.add_argument("--foes", type=Path, nargs="*", default=[], help="対戦相手と強さの測定に足す全結合モデル（.bin）")
    ap.add_argument("--minutes", type=float, default=0, help="この学習の合計時間。切れて続きから始めても、合計で数える")
    ap.add_argument("--distill-samples", type=float, default=60e6, help="写しに使う局面の数")
    ap.add_argument("--envs", type=int, default=4096 if cuda else 512)
    ap.add_argument("--horizon", type=int, default=32 if cuda else 16)
    ap.add_argument("--batch", type=int, default=8192 if cuda else 1024)
    ap.add_argument("--chunk", type=int, default=0 if cuda else 128, help="一度に Transformer に通す局面の数（0 = はじめに測って速いものを選ぶ）")
    ap.add_argument("--lr", type=float, default=7e-5)
    ap.add_argument("--lr-end", type=float, default=5e-6)
    ap.add_argument("--distill-lr", type=float, default=4e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.0015)
    ap.add_argument("--ent-end", type=float, default=3e-4)
    ap.add_argument("--ema", type=float, default=0.9995, help="重みの平均の取り方（1 回の更新ごとに、前の平均を残す割合）")
    ap.add_argument("--keep", type=float, default=0.4, help="PPO で方策を学ぶ局面の割合。有利・不利の見込み違い（advantage）の大きい順に選ぶ")
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--split", type=int, default=0, help="対局を何組に分け、片方を進める間にもう片方の手を選ぶか（0 = はじめに 1 と 2 を測って速い方）")
    ap.add_argument("--past-frac", type=float, default=0.2)
    ap.add_argument("--value-only", type=float, default=0.2, help="合法手を渡さず、価値だけを学ぶ局面の割合（先読みの採点用）。全部の局面からかたよりなく選ぶ")
    ap.add_argument("--eval-minutes", type=float, default=30)
    ap.add_argument("--eval-games", type=int, default=6000)
    ap.add_argument("--save-minutes", type=float, default=5)
    ap.add_argument("--pool-minutes", type=float, default=20)
    ap.add_argument("--seed", type=int, default=1)
    x = ap.parse_args()
    t_start = time.time()
    tune = {}  # 速さを測って決めるもの：名前 → [(候補, かかった秒の一覧)]
    if not x.chunk:
        x.chunk, tune["chunk"] = 1024, [(1024, []), (2048, []), (4096, [])]
    if not x.split:
        x.split = 1
        if cuda:
            tune["split"] = [(1, []), (2, [])]
    libc = ctypes.CDLL(None)
    dev = torch.device("cuda" if cuda else "cpu")
    half = torch.bfloat16 if not cuda or torch.cuda.is_bf16_supported(including_emulation=False) else None
    amp = (lambda: torch.autocast(dev.type, dtype=half)) if half else contextlib.nullcontext
    torch.backends.cuda.matmul.allow_tf32 = True
    sc.load_bundle(str(S15 / "bundle.json"))
    (x.out / "pool").mkdir(parents=True, exist_ok=True)
    say = lambda *a: print(time.strftime("[%H:%M:%S]"), *a, flush=True)  # noqa: E731

    teacher = Fc(x.teacher, dev, critic=True)
    last = x.out / "last.pt"
    st = torch.load(last, map_location="cpu", weights_only=False) if last.exists() else None
    focus = json.loads(x.focus.read_text()) if x.focus else None
    rival = Tok(load(torch.load(x.rival, map_location="cpu", weights_only=False)).to(dev).eval(), dev, amp, x.chunk) if x.rival else None
    first = None
    if x.start and not st:
        best = -1.0
        for f in x.start:
            z = torch.load(f, map_location="cpu", weights_only=False)
            if len(x.start) == 1:
                first = z
                break
            r = duel(Tok(load(z.get("ema", z["net"]) if "net" in z else z).to(dev).eval(), dev, amp, x.chunk), rival, dev, x.eval_games, focus=focus)
            say(f"始める元の候補 {f.parent.name}/{f.name}：{r['win']:.1%} ± {r['se']:.1%}（先攻 {r['first']:.1%}・後攻 {r['second']:.1%}、{r['eval_games']:,} 局）")
            if r["win"] > best:
                best, first, name = r["win"], z, f"{f.parent.name}/{f.name}"
        if len(x.start) > 1:
            say(f"{name} から始めます")
    full = st or (first if first and "net" in first else None)  # 学習の状態ごと持っているもの（policy.pt だけなら None）
    src = st["net"] if st else full.get("ema", full["net"]) if full else first  # 新しい学習は、ならした平均の重み（使うモデル）から始める
    torch.manual_seed(x.seed)
    net = (load(src) if src else TokenNet(torch.load(S15 / "space.pt", weights_only=False)["features"])).to(dev)
    critic = critic_of(None if full else teacher.critic_sd, dev)
    if full:
        critic.load_state_dict(full["critic_full"])
    ema = load(st["ema"] if st and "ema" in st else ckpt(net)).to(dev).eval()
    decay = [p for p in net.parameters() if p.ndim > 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 1e-4}, {"params": [p for p in net.parameters() if p.ndim < 2], "weight_decay": 0.0}], lr=x.lr, fused=True)
    optc = torch.optim.AdamW(critic.parameters(), lr=x.lr, weight_decay=1e-4, fused=True)
    c = {"samples": 0, "games": 0, "steps": 0, "ppo_samples": 0, "ppo_steps": 0, "minutes": 0.0, "run_minutes": 0.0}
    pf = None
    if src:
        c.update(src.get("count", {}))
    if full:
        opt.load_state_dict(full["opt"]); optc.load_state_dict(full["optc"]); pf = full["pfsp"]
    else:
        c["ppo_steps"] = 0  # オプティマイザの記憶がないので、学習率のならし運転からやり直す
    if not st:
        c["run_minutes"] = 0.0
        if src:
            atomic_save(src, x.out / "start.pt")
            if c["samples"] >= x.distill_samples:  # 始めたときの自分も対戦相手に入れる
                atomic_save(src, x.out / "pool" / f"s{c['samples'] / 1e6:09.2f}.pt")
    seed = x.seed * 1000 + c["steps"] % 1000 + int(time.time()) % 100000 * 1000
    rng, gen = random.Random(seed), torch.Generator(device=dev).manual_seed(seed)
    pfsp, me = Pfsp(1.0, rng, pf), Tok(net, dev, amp, x.chunk)
    N, T = x.envs, x.horizon
    ar = Arena(N, os.cpu_count(), make_decks(rng, focus=focus), x.past_frac, seed, rng, 0.6)
    extra_pp(ar, 0, N)
    past_slot, seat = torch.from_numpy(ar.past).to(dev), torch.from_numpy(ar.my_seat)
    say(f"{torch.cuda.get_device_name() if cuda else 'CPU'}｜Transformer {net.cfg['layers']} 層・幅 {net.cfg['d']}（{sum(p.numel() for p in net.parameters()) / 1e6:.2f}M）｜同時対戦 {N:,} × {T} 手"
        f"｜これまで {c['samples'] / 1e6:.2f}M 局面・{c['games']:,} 局｜{'写し' if c['samples'] < x.distill_samples else 'PPO'}から")

    z = lambda *s, t=torch.float32: torch.zeros(T, N, *s, dtype=t, device=dev)  # noqa: E731
    b_obs, b_orc, b_mask = z(OBS, t=torch.uint8), z(ORC, t=torch.uint8), z(A, t=torch.bool)
    b_act, b_dp, b_learn = z(t=torch.long), z(t=torch.long), z(t=torch.bool)
    b_logp, b_val, b_rew, b_done = z(), z(), z(), z()
    b_tl = None
    past, past_name = teacher, "teacher"
    foes = {f.stem: Fc(f, dev) for f in x.foes}
    start = Tok(load(torch.load(x.out / "start.pt", map_location="cpu", weights_only=False)).to(dev).eval(), dev, amp, x.chunk) if (x.out / "start.pt").exists() else None

    def files():
        return [Path("teacher"), *map(Path, foes), *sorted((x.out / "pool").glob("*.pt"))]

    def opponent(f):
        if f.name == "teacher" or f.name in foes:
            return foes.get(f.name, teacher), f.name
        return Tok(load(torch.load(f, map_location="cpu", weights_only=False)).to(dev).eval(), dev, amp, x.chunk), f.stem

    stepper = ThreadPoolExecutor(1)  # 対局は 1 本の列で順に進める（中は全コアで分担）

    def infer(lo, hi, beta):
        o_np, m_np = (ar.obs.reshape(N, OBS), ar.mask.reshape(N, A))
        s = slice(lo, hi)
        o = torch.from_numpy(o_np[s]).to(dev)
        m = merge(o, torch.from_numpy(m_np[s]).to(dev).bool())
        orc = torch.from_numpy(ar.orc.reshape(N, ORC)[s]).to(dev)
        dp = torch.from_numpy(ar.dp[s].astype(np.int64))
        theirs = past_slot[s] & (dp != seat[s]).to(dev)
        out = {"obs": o.clone(), "mask": m, "orc": orc.clone(), "dp": dp.to(dev)}
        with torch.no_grad(), amp():
            out["val"] = critic(o, orc).float()
        tl = None
        if beta is not None:
            tl, _ = teacher(o, m)
            out["tl"] = tl
        if beta is None or beta < 1:
            lg, _ = me(o, m)
        else:
            lg = tl
        a = draw(lg, gen)
        if beta:
            a = torch.where(torch.rand(hi - lo, device=dev, generator=gen) < beta, draw(tl, gen), a)
        if beta is None and theirs.any():
            i = theirs.nonzero().squeeze(1)
            a[i] = draw(past(o[i], m[i])[0], gen)
        out["logp"] = torch.log_softmax(lg, 1).gather(1, a[:, None]).squeeze(1)
        out["act"] = a
        out["learn"] = (m.sum(1) > 1) if beta is not None else ~theirs & (m.sum(1) > 1)
        return a.cpu().numpy(), out

    def rollout(beta):
        cut = [N * i // x.split for i in range(x.split + 1)]
        parts, jobs, tally = list(zip(cut, cut[1:])), [None] * x.split, []

        def advance(t, lo, hi, a):  # CPU で対局を進める。計算は別スレッドで続けられる
            acting = ar.dp[lo:hi].astype(np.int64)
            ar.step(a, lo, hi)
            rew, done = ar.rew[lo:hi].copy(), ar.done[lo:hi].copy()
            di = lo + np.flatnonzero(done)
            for i in di[ar.past[di]]:
                tally.append((0.5 if ar.rew[i] == 0 else float((ar.rew[i] > 0) == (acting[i - lo] == ar.my_seat[i])), 1))
            ar.redeal(di)
            extra_pp(ar, lo, hi)
            return rew, done.astype(np.float32), len(di)

        def settle(j):  # 組 j の対局が進み終わるのを待ち、結果を書く
            if jobs[j] is None:
                return 0
            (t, lo, hi), f = jobs[j]
            rew, done, g = f.result()
            b_rew[t, lo:hi], b_done[t, lo:hi] = torch.from_numpy(rew).to(dev), torch.from_numpy(done).to(dev)
            jobs[j] = None
            return g

        games = 0
        for t in range(T):
            for j, (lo, hi) in enumerate(parts):
                games += settle(j)
                a, out = infer(lo, hi, beta)
                for key, buf in (("obs", b_obs), ("mask", b_mask), ("orc", b_orc), ("dp", b_dp), ("val", b_val), ("logp", b_logp), ("act", b_act), ("learn", b_learn)):
                    buf[t, lo:hi] = out[key]
                if beta is not None:
                    b_tl[t, lo:hi] = out["tl"]
                jobs[j] = (t, lo, hi), stepper.submit(advance, t, lo, hi, a)
        games += sum(settle(j) for j in range(x.split))
        w, k = sum(v for v, _ in tally), len(tally)
        with torch.no_grad(), amp():
            nv = critic(torch.from_numpy(ar.obs.reshape(N, OBS)).to(dev), torch.from_numpy(ar.orc.reshape(N, ORC)).to(dev)).float()
        nd, last_a, adv = torch.from_numpy(ar.dp.astype(np.int64)).to(dev), torch.zeros(N, device=dev), torch.zeros(T, N, device=dev)
        for t in reversed(range(T)):  # 手番が相手に移ったら、価値の符号を反転する
            s = torch.where(nd == b_dp[t], x.gamma, -x.gamma) * (1 - b_done[t])
            last_a = b_rew[t] + s * nv - b_val[t] + 0.95 * s * last_a
            adv[t], nv, nd = last_a, b_val[t], b_dp[t]
        if beta is None:
            pfsp.record(past_name, w, k)
        return games, adv, (w / k if k else float("nan"))

    def update(loss, lr, warm, mix):
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        for q in opt.param_groups:
            q["lr"] = lr * min(1.0, warm / x.warmup)
        if torch.isfinite(loss):
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), mix)

    flat = lambda t: t.reshape(-1, *t.shape[2:])  # noqa: E731
    fit = lambda v, y: 1 - (v - y).square().mean() / (y.var() + 1e-8)  # noqa: E731  説明率

    def learn_distill(adv, lr):
        obs, orc, mask, lrn, tl, ret = *map(flat, (b_obs, b_orc, b_mask, b_learn, b_tl)), flat(adv + b_val)
        rows, out = torch.randperm(N * T, device=dev, generator=gen), []
        for idx in rows.chunk(max(1, round(len(rows) / x.batch))):
            o, m, y = obs[idx], mask[idx], ret[idx]
            vo = torch.rand(len(idx), device=dev, generator=gen) < x.value_only
            L = lrn[idx] & ~vo
            with torch.no_grad(), amp():
                vc = critic(o, orc[idx]).float()
            with amp():
                logits, v = net(o, m & ~vo[:, None], x.chunk)
            lp, q = torch.log_softmax(logits[L], 1), torch.log_softmax(tl[idx][L], 1)
            kl = (q.exp() * (q.clamp(min=-30) - lp.clamp(min=-30))).sum(1).mean()
            c["steps"] += 1
            update(kl + 0.25 * (v - 0.5 * (y + vc)).square().mean(), lr, c["steps"], 1.0)
            with torch.no_grad():
                out.append(torch.stack([-(lp.exp() * lp.clamp(min=-30)).sum(1).mean(), kl, (q.argmax(1) == lp.argmax(1)).float().mean(), fit(v, y), fit(vc, y)]))
        return np.array(torch.stack(out).mean(0).tolist())

    def learn_ppo(adv, ent, lr):
        """方策は |advantage| の大きい順に keep の割合だけで学ぶ（残りは勾配にほとんど効かない）。
        価値は、かたよらないように全部の局面から引いた別の局面で、先読みと同じく合法手を渡さずに学ぶ。"""
        obs, orc, mask, act, lrn, logp, ret = *map(flat, (b_obs, b_orc, b_mask, b_act, b_learn, b_logp)), flat(adv + b_val)
        can, fa = lrn.nonzero().squeeze(1), flat(adv)
        g = torch.zeros_like(fa)
        g[can] = (fa[can] - fa[can].mean()) / (fa[can].std() + 1e-8)  # しぼる前の全体でそろえる
        top = can[g[can].abs().topk(max(1, int(len(can) * x.keep))).indices]
        top = top[torch.randperm(len(top), device=dev, generator=gen)]
        rows, out = torch.randperm(N * T, device=dev, generator=gen), []
        k = max(1, round(len(rows) / x.batch))
        for idx, pi in zip(rows.chunk(k), top.tensor_split(k)):
            y = ret[idx]
            with amp():
                vc = critic(obs[idx], orc[idx]).float()
            nv = max(1, int(len(idx) * x.value_only))
            both = torch.cat([pi, idx[:nv]])
            m = mask[both]
            m[len(pi):] = False
            with amp():
                logits, v = net(obs[both], m, x.chunk)
            v, lp = v[len(pi):], torch.log_softmax(logits[:len(pi)], 1)
            ent_now = -(lp.exp() * lp.clamp(min=-30)).sum(1).mean()
            d = lp.gather(1, act[pi][:, None]).squeeze(1) - logp[pi]
            e = d.exp()
            gain = torch.min(e * g[pi], e.clamp(1 - x.clip, 1 + x.clip) * g[pi]).mean() * x.keep  # 全部で平均したときと同じ大きさにする
            c["steps"] += 1; c["ppo_steps"] += 1
            update(-gain - ent * ent_now + 0.25 * (v - 0.5 * (y[:nv] + vc[:nv].detach())).square().mean(), lr, c["ppo_steps"], 1 - x.ema)
            optc.zero_grad(); (0.5 * (vc - y).square().mean()).backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0); optc.step()
            with torch.no_grad():
                out.append(torch.stack([ent_now, ((e - 1) - d).mean(), ((e - 1).abs() > x.clip).float().mean(), fit(v, y[:nv]), fit(vc, y)]))
        return np.array(torch.stack(out).mean(0).tolist())

    def timed(name, f):
        """はじめの更新で候補を 3 回ずつ順に試し、1 回目（準備の時間が混じる）を除いた速い方に決める。学習はそのまま進む。"""
        todo = tune.get(name)
        if not todo:
            return f()
        cand, sec = min(todo, key=lambda z: len(z[1]))
        setattr(x, name, cand)
        t = time.time()
        r = f()
        if cuda:
            torch.cuda.synchronize()
        sec.append(time.time() - t)
        if all(len(z[1]) >= 3 for z in todo):
            setattr(x, name, min(todo, key=lambda z: min(z[1][1:]))[0])
            say(f"速さを測って決めました：{ {'chunk': '一度に計算する局面', 'split': '対局の組'}[name]} = {getattr(x, name)}（" + "・".join(f"{v}: {min(z[1:]):.2f} 秒" for v, z in todo) + "）")
            del tune[name]
        return r

    def policy(n=None):
        return ckpt(n or net, count=dict(c))

    def save():
        atomic_save({"net": policy(), "ema": policy(ema), "critic_full": critic.state_dict(), "opt": opt.state_dict(), "optc": optc.state_dict(), "pfsp": pfsp.stats}, last)
        atomic_save(policy(ema), x.out / "policy.pt")
        atomic_save(policy(), x.out / "policy_raw.pt")

    def evaluate(raw=False, own=True):
        who = Tok(net if raw else ema, dev, amp, x.chunk)
        net.eval()
        if focus:
            base = x.out / "base.json"
            r = duel(who, rival, dev, x.eval_games, focus=focus)
            if not base.exists():
                base.write_text(json.dumps(r, ensure_ascii=False))
            gap = r["win"] - json.loads(base.read_text())["win"]
            with open(x.out / "eval.jsonl", "a") as f:
                f.write(json.dumps({"vs": "focus", "raw": raw, **r, "gain": gap, **c, "time": time.time()}, ensure_ascii=False) + "\n")
            say(f"強さ{'（ならす前の重み）' if raw else ''}：{focus['name']}で {r['win']:.1%} ± {r['se']:.1%}（始めたときから {gap * 100:+.1f} ポイント、先攻 {r['first']:.1%}・後攻 {r['second']:.1%}、{r['eval_games']:,} 局、先読みなし）")
            say("　相手別：" + "・".join(f"{k} {w:.0%}" for k, (w, _) in r["by_class"].items()))
            return
        rivals = {**({f"全結合 {k}": v for k, v in foes.items()} or {"写す元の全結合": teacher}), **({"始めたときの自分": start} if start and own else {})}
        for name, op in rivals.items():
            r = duel(who, op, dev, x.eval_games)
            with open(x.out / "eval.jsonl", "a") as f:
                f.write(json.dumps({"vs": name, "raw": raw, **r, **c, "time": time.time()}, ensure_ascii=False) + "\n")
            say(f"強さ{'（ならす前の重み）' if raw else ''}：{name}に {r['win']:.1%} ± {r['se']:.1%}（先攻 {r['first']:.1%}・後攻 {r['second']:.1%}、{r['eval_games']:,} 局、先読みなし）")

    t_log = t_save = t_eval = t_pool = time.time()
    acc, n_acc, g_acc, s_acc, tr, tl_ = np.zeros(5), 0, 0, 0, 0.0, 0.0
    upd, base_min, base_run = 0, c["minutes"], c["run_minutes"]
    if src and not st and c["samples"] >= x.distill_samples:
        evaluate(own=False)  # 始める前の強さ。あとの数字と比べる基準
        t_log = t_eval = time.time()
    with contextlib.suppress(KeyboardInterrupt):
        while not x.minutes or c["run_minutes"] < x.minutes:
            distill = c["samples"] < x.distill_samples
            if distill and b_tl is None:
                b_tl = z(A)
            if not distill and b_tl is not None:
                b_tl = None
                atomic_save(policy(), x.out / "pool" / f"s{c['samples'] / 1e6:09.2f}.pt")
                say("写しを終えて、自己対戦の PPO に移ります")
                evaluate(); t_eval = time.time()
                acc, n_acc, g_acc, s_acc, tr, tl_, t_log = np.zeros(5), 0, 0, 0, 0.0, 0.0, time.time()
            if not distill and upd % 15 == 0:
                past, past_name = opponent(pfsp.pick(files()))
            prog = c["samples"] / x.distill_samples
            beta = max(0.0, 1 - 1.5 * prog) if distill else None
            ta = time.time()
            g, adv, vs = timed("split", lambda: rollout(beta))
            tb = time.time()
            if distill:
                lr, ent = x.lr + (x.distill_lr - x.lr) * 0.5 * (1 + math.cos(math.pi * min(1, prog))), 0
            else:
                left = max(0.0, 1 - c["run_minutes"] / x.minutes) if x.minutes else 1.0  # 残り時間の割合
                lr, ent = x.lr_end + (x.lr - x.lr_end) * 0.5 * (1 - math.cos(math.pi * left)), x.ent_end + (x.ent - x.ent_end) * left
            acc += timed("chunk", lambda: learn_distill(adv, lr) if distill else learn_ppo(adv, ent, lr)); n_acc += 1
            tr += tb - ta; tl_ += time.time() - tb
            upd += 1; g_acc += g; s_acc += N * T
            c["samples"] += N * T; c["games"] += g; c["ppo_samples"] += 0 if distill else N * T
            if not cuda and upd % 10 == 0:  # 局面ごとに形が違うので、使い終わったメモリがたまり続ける。ときどき返す
                libc.malloc_trim(0)
            now = time.time()
            c["minutes"], c["run_minutes"] = base_min + (now - t_start) / 60, base_run + (now - t_start) / 60
            if now - t_log > 60:
                a, dt = acc / n_acc, now - t_log
                row = {"phase": "distill" if distill else "ppo", **c, "games_s": g_acc / dt, "samples_s": s_acc / dt, "ent": a[0], "kl": a[1], "agree_or_clip": a[2], "ev": a[3], "ev_oracle": a[4], "time": now}
                with open(x.out / "log.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")
                say(f"{'写し' if distill else 'PPO'} {c['samples'] / 1e6:.2f}M 局面・{c['games']:,} 局｜毎秒 {s_acc / dt:,.0f} 局面・{g_acc / dt:.1f} 局（対局 {tr / dt:.0%}・学習 {tl_ / dt:.0%}）｜"
                    + (f"同じ手 {a[2]:.1%}・ずれ {a[1]:.3f}" if distill else f"KL {a[1]:.4f}・clip {a[2]:.2f}・{past_name} に {vs:.0%}") + f"｜エントロピー {a[0]:.3f}｜学習率 {lr:.1e}｜価値の説明率 {a[3]:.2f}（隠れた情報つき {a[4]:.2f}）")
                acc, n_acc, g_acc, s_acc, tr, tl_, t_log = np.zeros(5), 0, 0, 0, 0.0, 0.0, now
            if now - t_save > 60 * x.save_minutes:
                save(); t_save = time.time()
            if not distill and now - t_pool > 60 * x.pool_minutes:
                atomic_save(policy(), x.out / "pool" / f"s{c['samples'] / 1e6:09.2f}.pt"); t_pool = time.time()
                old = sorted((x.out / "pool").glob("*.pt"))
                for f in old[1:-20:2] if len(old) > 40 else []:
                    f.unlink()
            if now - t_eval > 60 * x.eval_minutes:
                evaluate(); t_eval = time.time()
                acc, n_acc, g_acc, s_acc, tr, tl_, t_log = np.zeros(5), 0, 0, 0, 0.0, 0.0, time.time()
    save()
    say("時間になったので保存して終わります")
    evaluate()
    evaluate(raw=True)


if __name__ == "__main__":
    main()
