"""CardNet（段階12）と学習用の部品（段階6）を、4 コア CPU で速く回すための計算。

- 重みは 1 本の長いベクトルに並べる（平均・最適化・受け渡しが 1 回の計算で済む）。
- 行列積は bf16（AMX / AVX512-BF16 があると 3〜4 倍速い）。最後の層と損失は fp32。
- 入力の列は、よく使う順に並べ替えて持つ（order2.npz）。その束で使っていない後ろの列は計算から外す。結果は変わらない。
"""
import ctypes
import glob
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from card_net import BAGS, NARROW, ROWS, SLOTS, CardNet  # noqa: E402
import amxnet as ax  # noqa: E402
import feats  # noqa: E402
from plus import THREAT_FIELDS, threat_target  # noqa: E402

OBS, ORC, A = 1792 + feats.N, 256, 112  # OBS = 観察 1,792 + 追加の入力
CH, CH2 = 1024, 512  # 隠れた情報を見る価値ネット


def n_in(dim):
    return (sum(k for _, k, _, _ in SLOTS) + len(BAGS)) * dim


def layout(hidden, hidden2, dim, nfeat, blocks):
    net = [("body.0.weight", (hidden, OBS)), ("body.0.bias", (hidden,)), ("body.2.weight", (hidden2, hidden)), ("body.2.bias", (hidden2,)),
           ("policy.weight", (A, hidden2)), ("policy.bias", (A,)), ("value.weight", (1, hidden2)), ("value.bias", (1,)),
           ("card.weight", (ROWS, dim)), ("feature.weight", (dim, nfeat)), ("mix.weight", (hidden, n_in(dim))), ("mix.bias", (hidden,))]
    net += [(f"res{i}.{m}.{k}", s) for i in range(blocks) for m, o, n in (("a", NARROW, hidden2), ("b", hidden2, NARROW)) for k, s in (("weight", (o, n)), ("bias", (o,)))]
    plus = [("critic.net.0.weight", (CH, OBS + ORC)), ("critic.net.0.bias", (CH,)), ("critic.net.2.weight", (CH2, CH)), ("critic.net.2.bias", (CH2,)),
            ("critic.net.4.weight", (1, CH2)), ("critic.net.4.bias", (1,)),
            ("aux.0.weight", (256, hidden2)), ("aux.0.bias", (256,)), ("aux.2.weight", (len(THREAT_FIELDS), 256)), ("aux.2.bias", (len(THREAT_FIELDS),))]
    return net, plus


class Space:
    """重みの並び。args は CardNet の設定、features はカードの特徴（学習しない）。"""

    def __init__(self, args, features):
        self.args, self.features = dict(args), features
        self.net, self.plus = layout(args["hidden"], args["hidden2"], args["dim"], args["features"], args["blocks"])
        self.blocks = args["blocks"]
        self.at, n = {}, 0
        for name, shape in self.net + self.plus:
            size = torch.Size(shape).numel()
            self.at[name] = (n, size, shape)
            n += size
            if name == self.net[-1][0]:
                self.n_net = n
        self.n = n
        self.dim = dim = args["dim"]
        self.n_slot = sum(k for _, k, _, _ in SLOTS)
        self.slot_low = torch.tensor([o + i * s + c for o, k, s, c in SLOTS for i in range(k)])
        self.bag_len = [k for _, k, _, _ in BAGS]
        self.bag_c = (ctypes.c_long * len(BAGS))(*self.bag_len)
        # 並べ替え。body.0 の列 = obs、critic.net.0 の列 = oracle・obs、mix の列 = まとめて足す欄・枠
        z = np.load(HERE / "order2.npz")
        self.obs_order, slot, orc = (torch.from_numpy(z[k]).long() for k in ("obs", "slot", "orc"))
        self.orc_order, self.slot_low = orc, self.slot_low[slot]
        self.low_all = torch.cat([self.slot_low, torch.tensor([o + i * s + c for o, k, s, c in BAGS for i in range(k)])])
        n_slot = self.n_slot * dim
        self.perm = {"body.0.weight": self.obs_order, "critic.net.0.weight": torch.cat([orc + OBS, self.obs_order]),
                     "mix.weight": torch.cat([torch.arange(n_slot, n_in(dim)), (slot[:, None] * dim + torch.arange(dim)).flatten()])}

    def views(self, vec):
        return {k: vec[a:a + n].view(shape) for k, (a, n, shape) in self.at.items() if a + n <= len(vec)}

    def pack(self, sd, plus=None):
        vec = torch.zeros(self.n if plus is not None else self.n_net)
        v = self.views(vec)
        for src, names in ((sd, self.net), (plus, self.plus if plus is not None else [])):
            for name, _ in names:
                v[name].copy_(src[name][:, self.perm[name]] if name in self.perm else src[name])
        return vec

    def ckpt(self, vec, **extra):
        """いままでの道具（duel.py・export.py）が読める形。"""
        v = self.views(vec)
        model = {name: v[name].detach().clone().float() for name, _ in self.net}
        for name in ("body.0.weight", "mix.weight"):
            model[name][:, self.perm[name]] = v[name].detach().float()
        model["features"] = self.features
        return {"arch": "card", "model": model, "args": self.args, **extra}


def take(x, cols):
    return x.gather(1, cols.expand(len(x), -1))


def prep(sp, obs, orc=None):
    """観察を、計算で使う形にそろえる。(並べ替えた obs, カード番号 [枠, まとめて足す欄], 並べ替えた oracle)。対局のとき 1 回だけ作り、学習でも使う。"""
    tok = (take(obs, sp.low_all).short() + 256 * take(obs, sp.low_all + 1).short()).clamp_(0, ROWS - 1)
    return take(torch.cat([obs, feats.extra(obs)], 1), sp.obs_order), tok, None if orc is None else take(orc, sp.orc_order)


def _load():
    """C で書いた表引き（emb.c）。読めないマシンでは PyTorch の計算を使う（結果は同じ）。"""
    try:
        if "avx512dq" not in Path("/proc/cpuinfo").read_text():
            return None
        gomp = glob.glob(os.path.dirname(torch.__file__) + "/lib/libgomp*")
        ctypes.CDLL(gomp[0], mode=ctypes.RTLD_GLOBAL)
        lib = ctypes.CDLL(str(HERE / "libemb.so"))
        p, n = ctypes.c_void_p, ctypes.c_long
        lib.emb_fwd.argtypes = [p, p, n, n, n, n, n, p, p, n]
        lib.emb_bwd.argtypes = [p, n, p, n, n, n, n, n, p, p, n]
        return lib
    except (OSError, IndexError):
        return None


LIB = _load()


class CardLookup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, table, tok, sp, k):
        ctx.a = (tok, sp, k)
        out = torch.empty(len(tok), (len(BAGS) + k) * sp.dim)
        LIB.emb_fwd(table.data_ptr(), tok.data_ptr(), tok.shape[1], len(tok), sp.n_slot, k, len(BAGS), sp.bag_c, out.data_ptr(), out.shape[1])
        return out

    @staticmethod
    def backward(ctx, g):
        tok, sp, k = ctx.a
        g, out = g.contiguous(), torch.empty(ROWS, sp.dim)
        LIB.emb_bwd(g.data_ptr(), g.shape[1], tok.data_ptr(), tok.shape[1], len(tok), sp.n_slot, k, len(BAGS), sp.bag_c, out.data_ptr(), ROWS)
        return out, None, None, None


def cards(sp, tok, table, k):
    """[まとめて足す欄, 枠 k 個] のカードの表の値。"""
    if LIB is not None and sp.dim == 32:
        return CardLookup.apply(table.contiguous(), tok.contiguous(), sp, k)
    return torch.cat([bag_sum(sp, tok, table), F.embedding(tok[:, :k].int(), table).flatten(1)], 1)


def lin(x, w, b):
    """F.linear の bias つきは bf16 だと遅いので、掛けてから足す。"""
    return F.linear(x, w) + b


def last_used(x):
    """使っている最後の列 + 1（列はよく使う順）。"""
    if ax.OK and x.dtype in (torch.uint8, torch.int16):
        k = x.element_size()
        return (ax.last_col(x.view(torch.uint8)) + k - 1) // k
    on = x.amax(0).nonzero()
    return int(on[-1]) + 1 if len(on) else 1


def bag_sum(sp, tok, table):
    return torch.cat([F.embedding_bag(t.int(), table, mode="sum") for t in tok[:, sp.n_slot:].split(sp.bag_len, 1)], 1) / 4


def empty_bias(sp, w, n, table):
    """外した枠（全部空）が足すはずの値。空を表す番号 0 の行も学習で動くので、定数として足し戻す。"""
    if n >= sp.n_slot:
        return 0.0
    return w[:, (len(BAGS) + n) * sp.dim:].reshape(len(w), sp.n_slot - n, sp.dim).sum(1) @ table[0]


def deep(sp, v, h, bf=None):
    """足した層。h に、もう 2 層ぶんの計算を足し戻すことをくり返す。"""
    w = bf or (lambda k: v[k].bfloat16())
    for i in range(sp.blocks):
        a = F.linear(h.bfloat16(), w(f"res{i}.a.weight")) + w(f"res{i}.a.bias")
        h = h + (F.linear(a.relu(), w(f"res{i}.b.weight")) + w(f"res{i}.b.bias")).float()
    return h


class Policy:
    """推論だけ（対局用）。重みは作ったときのまま。使う列が増えたときだけ行列を組み直す。"""

    def __init__(self, sp: Space, vec, critic=False):
        self.sp, self.critic = sp, critic
        self.v = v = {k: t.detach() for k, t in sp.views(vec).items()}
        self.table = v["card.weight"] + sp.features @ v["feature.weight"].t()
        self.w2, self.b2 = v["body.2.weight"].bfloat16(), v["body.2.bias"].bfloat16()
        self.res = {k: t.bfloat16() for k, t in v.items() if k.startswith("res")}
        if ax.OK and sp.dim == 32:
            self.res = [(ax.pack([v[f"res{i}.a.weight"]]), v[f"res{i}.a.bias"], ax.pack([v[f"res{i}.b.weight"]]), v[f"res{i}.b.bias"]) for i in range(sp.blocks)]
        self.n_obs = self.n_slot = self.n_orc = self.n_cobs = 0
        self.amx = ax.OK and sp.dim == 32
        if self.amx:
            self.w2 = ax.pack([v["body.2.weight"]])
            if critic:
                self.cw2 = ax.pack([v["critic.net.2.weight"]])
            return
        if critic:
            self.cb1 = v["critic.net.0.bias"].bfloat16()
            self.cw2, self.cb2 = v["critic.net.2.weight"].bfloat16(), v["critic.net.2.bias"].bfloat16()

    @torch.inference_mode()
    def __call__(self, x, tok, r=None):
        """x, tok, r は prep の結果。"""
        sp, v = self.sp, self.v
        slot = tok[:, :sp.n_slot]
        n, k = last_used(x), last_used(slot)
        if self.amx:
            n = ax.up(n)
            if n > self.n_obs or k > self.n_slot:
                self.n_obs, self.n_slot = max(n, self.n_obs), max(k, self.n_slot)
                self.W = ax.pack([v["body.0.weight"][:, :self.n_obs], v["mix.weight"][:, :(len(BAGS) + self.n_slot) * 32]])
                self.b1 = v["body.0.bias"] + v["mix.bias"] + empty_bias(sp, v["mix.weight"], 0, self.table)
            q = ax.make_in(len(x), ax.order(tok, sp.n_slot), [x], [self.n_obs], (self.table, tok, sp.n_slot, self.n_slot, sp.bag_c))
            q.back = 1
            h = ax.forward(q, self.W, self.b1, self.w2, v["body.2.bias"])[0]
            for a, ab, b, bb in self.res:
                h = h + ax.lin(ax.lin(h, a, ab).relu_(), b, bb)
            logits, val = F.linear(h, v["policy.weight"], v["policy.bias"]), torch.tanh(F.linear(h, v["value.weight"], v["value.bias"])).squeeze(1)
            return logits, val, None if r is None else self.value(x, r)
        if n > self.n_obs or k > self.n_slot:
            self.n_obs, self.n_slot = max(n, self.n_obs), max(k, self.n_slot)
            self.W = torch.cat([v["body.0.weight"][:, :self.n_obs], v["mix.weight"][:, :(len(BAGS) + self.n_slot) * sp.dim]], 1).bfloat16()
            self.b1 = (v["body.0.bias"] + v["mix.bias"] + empty_bias(sp, v["mix.weight"], self.n_slot, self.table)).bfloat16()
        x = x[:, :self.n_obs].float().mul_(1 / 255).bfloat16()
        E = cards(sp, tok, self.table, self.n_slot).bfloat16()
        h = F.linear(torch.cat([x, E], 1), self.W).add_(self.b1).relu_()
        h = F.linear(h, self.w2).add_(self.b2).relu_().float()
        h = deep(sp, v, h, self.res.__getitem__)
        logits, val = F.linear(h, v["policy.weight"], v["policy.bias"]), torch.tanh(F.linear(h, v["value.weight"], v["value.bias"])).squeeze(1)
        return logits, val, None if r is None else self.value(x, r)

    @torch.inference_mode()
    def value(self, x, r):
        """隠れた情報を見る価値。x・r は prep の結果。"""
        v = self.v
        if self.amx:
            n, m = ax.up(last_used(x)), ax.up(last_used(r))
            if n > self.n_cobs or m > self.n_orc:
                self.n_cobs, self.n_orc = max(n, self.n_cobs), max(m, self.n_orc)
                w = v["critic.net.0.weight"]
                self.CW = ax.pack([w[:, :self.n_orc], w[:, ORC:ORC + self.n_cobs]])
            q = ax.make_in(len(x), None, [r, x], [self.n_orc, self.n_cobs])
            c = ax.forward(q, self.CW, v["critic.net.0.bias"], self.cw2, v["critic.net.2.bias"])[0]
            return torch.tanh(F.linear(c, v["critic.net.4.weight"], v["critic.net.4.bias"])).squeeze(1)
        if x.dtype == torch.uint8:
            n = last_used(x)
            x = x[:, :n].float().mul_(1 / 255).bfloat16()
        n, m = x.shape[1], last_used(r)
        w = v["critic.net.0.weight"]
        c = F.linear(x, w[:, ORC:ORC + n].bfloat16()).add_(self.cb1) + F.linear(r[:, :m].float().mul_(1 / 255).bfloat16(), w[:, :m].bfloat16())
        c = F.linear(c.relu_(), self.cw2).add_(self.cb2).relu_().float()
        return torch.tanh(F.linear(c, v["critic.net.4.weight"], v["critic.net.4.bias"])).squeeze(1)


class Leaves:
    """学習する重み。1 本のベクトル vec と勾配 vec.grad を共有したまま、層ごとに微分する。"""

    def __init__(self, sp: Space, vec):
        self.vec = vec
        vec.grad = torch.zeros_like(vec)
        self.v = {k: t.detach().requires_grad_() for k, t in sp.views(vec).items()}
        for k, g in sp.views(vec.grad).items():
            self.v[k].grad = g


def by_slots(sp, tok, idx):
    """使う行を、空の枠が集まる順に並べる（計算が速くなるだけで、束の中身は同じ）。"""
    return ax.order(tok, sp.n_slot, idx) if ax.OK else idx


class EmptyBias(torch.autograd.Function):
    """全部の枠が空のとき、枠が足す値。重みの勾配は g へ直接足す。"""

    @staticmethod
    def forward(ctx, table, sp, w, g):
        at = len(BAGS) * sp.dim
        ctx.w = w[:, at:].reshape(len(w), sp.n_slot, sp.dim).sum(1)
        ctx.g, ctx.t0, ctx.shape = g[:, at:], table[0].clone(), table.shape
        return ctx.w @ table[0]

    @staticmethod
    def backward(ctx, d):
        ctx.g.addr_(d, ctx.t0.repeat(ctx.g.shape[1] // len(ctx.t0)))
        out = torch.zeros(ctx.shape)
        out[0] = d @ ctx.w
        return out, None, None, None


def train_amx(sp, v, x, tok, r, idx):
    """train_forward と同じ計算（amx.c）。idx = 使う行（ax.order で並べておくと速い）。v は Leaves の重み（.grad がある）"""
    n, k, m = ax.up(last_used(x)), last_used(tok[:, :sp.n_slot]), ax.up(last_used(r))
    d = lambda name, a, b: (v[name].detach()[:, a:b], v[name].grad[:, a:b])  # noqa: E731
    e = (len(BAGS) + k) * sp.dim
    table = v["card.weight"] + sp.features @ v["feature.weight"].t()
    # 枠の値は「表の 0 行目（空）との差」で掛け、0 行目の分は全部の枠についてバイアスに足す（空の枠の計算を飛ばせる。結果は同じ）
    b = v["body.0.bias"] + v["mix.bias"] + EmptyBias.apply(table, sp, v["mix.weight"].detach(), v["mix.weight"].grad)
    S = len(x) if idx is None else len(idx)
    (w0, g0), (w1, g1), (w2, g2) = d("body.0.weight", 0, n), d("mix.weight", 0, e), d("body.2.weight", 0, None)
    q = ax.make_in(S, idx, [x], [n], (table.detach(), tok, sp.n_slot, k, sp.bag_c))
    h = ax.Mlp.apply(b, v["body.2.bias"], table, "p", q, [w0, w1], [g0, g1], w2, g2)
    for i in range(sp.blocks):
        a, b = (ax.Lin.apply, v[f"res{i}.a.weight"], v[f"res{i}.a.bias"]), (ax.Lin.apply, v[f"res{i}.b.weight"], v[f"res{i}.b.bias"])
        t = (a[0](h, a[1].detach(), a[1].grad, f"r{i}a") + a[2]).relu()
        h = h + b[0](t, b[1].detach(), b[1].grad, f"r{i}b") + b[2]
    names = ("policy.weight", "value.weight", "aux.0.weight")
    lg, val, a0 = ax.Heads.apply(h, [v[k].detach() for k in names[:2]], v[names[2]].detach(), [v[k].grad for k in names])
    logits, val = lg + v["policy.bias"], torch.tanh(val + v["value.bias"]).squeeze(1)
    aux = F.linear((a0 + v["aux.0.bias"]).relu(), v["aux.2.weight"], v["aux.2.bias"])
    (w0, g0), (w1, g1), (w2, g2) = d("critic.net.0.weight", 0, m), d("critic.net.0.weight", ORC, ORC + n), d("critic.net.2.weight", 0, None)
    c = ax.Mlp.apply(v["critic.net.0.bias"], v["critic.net.2.bias"], None, "c", ax.make_in(S, idx, [r, x], [m, n]), [w0, w1], [g0, g1], w2, g2)
    return logits, val, torch.tanh(F.linear(c, v["critic.net.4.weight"], v["critic.net.4.bias"])).squeeze(1), aux


def train_forward(sp: Space, v, x, tok, r, idx=None):
    """学習用。(logits, 公開の価値, 隠れた情報を見る価値, 脅威の予測)。idx = 使う行（None = 全部）"""
    if ax.OK and sp.dim == 32 and v["body.0.weight"].grad is not None:
        return train_amx(sp, v, x, tok, r, idx)
    if idx is not None:
        x, tok, r = x[idx], tok[idx], r[idx]
    slot = tok[:, :sp.n_slot]
    n, k, m = last_used(x), last_used(slot), last_used(r)
    x = x[:, :n].float().mul_(1 / 255).bfloat16()
    table = v["card.weight"] + sp.features @ v["feature.weight"].t()
    E = cards(sp, tok, table, k).bfloat16()
    b = v["body.0.bias"] + v["mix.bias"] + empty_bias(sp, v["mix.weight"], k, table)
    # obs は微分が要らないので、カードの道と分けて掛ける
    h = lin(x, v["body.0.weight"][:, :n].bfloat16(), b.bfloat16()) + F.linear(E, v["mix.weight"][:, :(len(BAGS) + k) * sp.dim].bfloat16())
    h = lin(h.relu(), v["body.2.weight"].bfloat16(), v["body.2.bias"].bfloat16()).relu()
    hf = deep(sp, v, h.float())
    logits = F.linear(hf, v["policy.weight"], v["policy.bias"])
    val = torch.tanh(F.linear(hf, v["value.weight"], v["value.bias"])).squeeze(1)
    aux = F.linear(lin(hf.bfloat16(), v["aux.0.weight"].bfloat16(), v["aux.0.bias"].bfloat16()).relu().float(), v["aux.2.weight"], v["aux.2.bias"])
    cw = v["critic.net.0.weight"]
    c = lin(x, cw[:, ORC:ORC + n].bfloat16(), v["critic.net.0.bias"].bfloat16()) + F.linear(r[:, :m].float().mul_(1 / 255).bfloat16(), cw[:, :m].bfloat16())
    c = lin(c.relu(), v["critic.net.2.weight"].bfloat16(), v["critic.net.2.bias"].bfloat16()).relu().float()
    return logits, val, torch.tanh(F.linear(c, v["critic.net.4.weight"], v["critic.net.4.bias"])).squeeze(1), aux


def new_plus(hidden2, seed=0):
    from plus import OracleCritic
    torch.manual_seed(seed)
    c = OracleCritic(CH, CH2, OBS)
    aux = torch.nn.Sequential(torch.nn.Linear(hidden2, 256), torch.nn.ReLU(), torch.nn.Linear(256, len(THREAT_FIELDS)))
    return {**{f"critic.{k}": t for k, t in c.state_dict().items()}, **{f"aux.{k}": t for k, t in aux.state_dict().items()}}
