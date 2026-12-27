"""libtrunk.so（trunk.c）を PyTorch の微分につなぐ。

    fast = FastNet(net)            # net は TokenNet。重みは共有する
    logits, value = fast(obs, mask)   # TokenNet.forward と同じ答え。そのまま backward() できる

本体（3 層）だけを C で計算し、トークン作りと最後の頭は PyTorch のまま。重みを変えたら次の呼び出しで読み直す。
"""
import ctypes as C
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tokennet import A, NEG

LIB = C.CDLL(str(Path(__file__).resolve().parent / os.environ.get("TRUNK_LIB", "libtrunk.so")))
LIB.tr_new.restype, LIB.tr_new.argtypes = C.c_void_p, [C.c_int]
LIB.tr_nparam.restype, LIB.tr_nparam.argtypes = C.c_long, [C.c_void_p]
LIB.tr_weights.argtypes = [C.c_void_p, C.c_void_p, C.c_int]
LIB.tr_forward.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_int]
LIB.tr_backward.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p]


class _Run(torch.autograd.Function):
    @staticmethod
    def forward(ctx, own, x, start, *params):
        ctx.own, ctx.start = own, start
        y = x.detach().clone()
        own.call(y, start, True)
        return y

    @staticmethod
    def backward(ctx, g):
        own = ctx.own
        g = g.contiguous().clone()
        flat = torch.empty(own.np)
        LIB.tr_backward(own.t, g.data_ptr(), flat.data_ptr())
        return (None, g, None, *[p.view(s) for p, s in zip(flat.split(own.sizes), own.shapes)])


class FastNet:
    def __init__(self, net):
        self.net = net
        self.t = LIB.tr_new(len(net.blocks))
        if not self.t:
            raise RuntimeError("この CPU では使えません（AVX-512 が要る）")
        ps = []
        for b in net.blocks:
            for m in (b.n1, b.qkv, b.out, b.n2, b.up, b.down):
                ps += [m.weight, m.bias]
        self.params = [*ps, net.norm.weight, net.norm.bias]
        self.shapes, self.sizes = [p.shape for p in self.params], [p.numel() for p in self.params]
        self.np = LIB.tr_nparam(self.t)
        assert self.np == sum(self.sizes)
        self.seen = None

    def call(self, x, start, back):
        """x[M,256] をその場で本体に通す。"""
        now = tuple(p._version for p in self.params) + tuple(p.data_ptr() for p in self.params), back
        if self.seen is None or self.seen[0] != now[0] or (back and not self.seen[1]):
            ptr = (C.c_void_p * len(self.params))(*[p.data_ptr() for p in self.params])
            LIB.tr_weights(self.t, ptr, int(back))
            self.seen = now
        if LIB.tr_forward(self.t, x.data_ptr(), start.ctypes.data, len(start) - 1, int(back)):
            raise RuntimeError("トークンの数が多すぎます")

    def __call__(self, obs, mask):
        net, N = self.net, obs.shape[0]
        tok, who, (first, ab, aa) = net.tokens(obs, mask)
        order = torch.argsort(who, stable=True)            # 局面ごとに 全体 → カード → 要約 → 合法手
        n = torch.bincount(who, minlength=N)
        start = np.zeros(N + 1, np.int32); start[1:] = n.cumsum(0).numpy()
        rank = torch.empty_like(order); rank[order] = torch.arange(len(order))
        x = tok.index_select(0, order)
        if torch.is_grad_enabled():
            y = _Run.apply(self, x, start, *self.params)
        else:
            y = x
            self.call(y, start, False)
        head = torch.from_numpy(start[:-1].astype(np.int64))
        h_g = y.index_select(0, head)
        h_m = torch.zeros(N, y.shape[1]).index_add(0, who.index_select(0, order), y) / n[:, None]
        h_a = y.index_select(0, rank[first:])
        s = (net.q(h_g).index_select(0, ab) * net.k(h_a)).sum(1) / math.sqrt(y.shape[1])
        logits = torch.full((N, A), NEG).index_put((ab, aa), s)
        value = torch.tanh(net.v2(F.gelu(net.v1(torch.cat([h_g, h_m], 1))))).squeeze(1)
        return logits, value
