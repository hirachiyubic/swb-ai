"""作業役・まとめ役・測定で共通の部品。

重みは、TokenNet のパラメータと、隠れた情報を見る価値ネット（critic）のパラメータを、この順に 1 本につないだベクトルで受け渡す。
"""
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

for k in ("ONEDNN_PRIMITIVE_CACHE_CAPACITY", "LRU_CACHE_CAPACITY"):
    os.environ.setdefault(k, "32")
os.environ.setdefault("GOMP_SPINCOUNT", "1000")
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import swb_core as sc  # noqa: E402
import fasttrunk  # noqa: E402
from fastpolicy import FastPolicy  # noqa: E402
from tokennet import TokenNet, load  # noqa: E402
from train_ppo import Arena  # noqa: E402
from train_token import Critic, Fc, critic_of, duel, make_decks  # noqa: E402,F401

CPU = torch.device("cpu")
SCALE = 256.0  # 差分は小さいので、fp16 で送るときに桁が落ちないように大きくしておく


def load_bundle():
    sc.load_bundle(str(HERE / "bundle.json"))


def features():
    return torch.load(HERE / "space.pt", weights_only=False)["features"]


def pack(*mods):
    return torch.cat([p.detach().flatten() for m in mods for p in m.parameters()]).float()


@torch.no_grad()
def unpack(vec, *mods):
    at = 0
    for m in mods:
        for p in m.parameters():
            p.copy_(vec[at:at + p.numel()].view_as(p))
            at += p.numel()


def size(*mods):
    return sum(p.numel() for m in mods for p in m.parameters())


class Actor:
    """手の点数と形勢判断（微分なし）。AMX のある CPU では使い回しつきの fasttoken、なければ trunk.c（そのほうが速い）。"""

    def __init__(self, net, threads):
        self.net = net
        self.trunk = fasttrunk.FastNet(net)
        self.fast = FastPolicy(net, threads) if fasttrunk.LIB.tr_amx() else None

    def reload(self):
        self.trunk.reload()
        if self.fast:
            self.fast.reload(self.net)

    @torch.no_grad()
    def __call__(self, obs, mask):
        return self.fast(obs, mask) if self.fast else self.trunk(obs, mask)


def net_of(path):
    """policy.pt の形のファイルから TokenNet を作る。"""
    return load(torch.load(path, map_location="cpu", weights_only=False)).eval()


def focus_of(name):
    return json.loads((HERE / name).read_text()) if name else None


class League:
    """練習相手の集まり。相手のデッキごとに、それを一番うまく打てるモデル（40 枚の重なりが一番多いデッキのもの）が打つ。"""

    def __init__(self, members, threads):
        self.m = [{**m, "cards": sorted(m["cards"])} for m in members]
        self.actors = [Actor(net_of(m["file"]), threads) for m in members]
        self.count = [Counter(m["cards"]) for m in self.m]
        self.memo = {}
        self.exact = {tuple(m["cards"]): i for i, m in reversed(list(enumerate(members)))}  # 並び順まで同じなら、そのメンバー本人（同じ 40 枚で別のモデルを見分ける）

    def who(self, cards, cls):
        if tuple(cards) in self.exact:
            return self.exact[tuple(cards)]
        k = (cls, tuple(sorted(cards)))
        if k not in self.memo:
            c = Counter(k[1])
            self.memo[k] = max(range(len(self.m)), key=lambda i: (self.m[i]["class_id"] == cls, sum((c & self.count[i]).values()), -i))
        return self.memo[k]

    def logits(self, obs, mask, who):
        out = torch.empty(mask.shape)
        for w in set(who.tolist()):
            i = (who == w).nonzero().squeeze(1)
            out[i] = self.actors[w](obs[i], mask[i])[0]
        return out


def watch_decks(ar):
    """配り直しのたびに、相手のデッキを ar.opp_deck に控える（Arena を作る前に呼ぶ）。"""
    old = Arena._new_pair

    def new(self, i):
        p = old(self, i)
        if not hasattr(self, "opp_deck"):
            self.opp_deck = {}
        self.opp_deck[i] = (p[2], p[3]) if self.my_seat[i] == 0 else (p[0], p[1])
        return p
    if not getattr(old, "watched", False):
        new.watched = True
        Arena._new_pair = new


def cap_mirror(d, cards, cap):
    """自分とほぼ同じデッキ（40 枚のうち 35 枚以上が同じ）に当たる割合を、全体の cap までにする。"""
    if cards and cap < 1:
        c = Counter(cards)
        same = [sum((Counter(p[0]) & c).values()) >= 35 for p in d.pool]
        a, b = sum(w for w, s in zip(d.weights, same) if s), sum(w for w, s in zip(d.weights, same) if not s)
        if a > cap * (a + b):
            d.weights = [w * cap / a if s else w * (1 - cap) / b for w, s in zip(d.weights, same)]
    return d


def add_league(d, members, share):
    """練習相手のデッキそのものを、全体の share だけ混ぜる。勝率の低い相手ほど多く当たる。"""
    if members and share:
        s = sum(m["w"] for m in members)
        k = sum(d.weights)
        d.weights = [w / k * (1 - share) for w in d.weights] + [share * m["w"] / s for m in members]
        d.pool = d.pool + [(m["cards"], m["class_id"], m["name"], "", 0) for m in members]
    return d


def selfcheck(net, obs, mask):
    """この機械で、C の計算が PyTorch と同じ答え・同じ勾配になるかを、重みを 1 回更新した後で確かめる。→ (合格か, 数字)"""
    net = load({"cfg": net.cfg, "model": net.state_dict()}).eval()
    trunk, actor, opt = fasttrunk.FastNet(net), Actor(net, torch.get_num_threads()), torch.optim.AdamW(net.parameters(), lr=1e-3, fused=True)
    actor(obs, mask)
    trunk(obs, mask)[1].sum().backward()
    opt.step()
    actor.reload()

    def run(f):
        net.zero_grad()
        lg, v = f(obs, mask)
        (torch.log_softmax(lg, 1).masked_fill(~mask, 0).sum(1).mean() + (v * torch.arange(len(v)).float().cos()).mean()).backward()
        g = torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None]).clone()
        net.zero_grad()
        return lg.detach(), v.detach(), g
    a, b = run(net), run(trunk)
    c = actor(obs, mask)
    p = torch.log_softmax(a[0], 1).exp()
    r = {"policy": max(float((p - torch.log_softmax(x, 1).exp()).abs().max()) for x in (b[0], c[0])), "value": max(float((a[1] - x).abs().max()) for x in (b[1], c[1])),
         "grad": float((a[2] - b[2]).norm() / a[2].norm())}
    return r["policy"] < 0.1 and r["value"] < 0.03 and r["grad"] < 0.1, {k: round(v, 5) for k, v in r.items()}
