"""fasttoken.c を使って、手の点数と形勢判断を速く計算する（微分なし）。対局を進めるときと、強さの測定で使う。

    p = FastPolicy(net, threads)      # net は TokenNet
    logits, value = p(obs, mask)
    p.reload(net)                     # 重みが変わったら読み直す
"""
import ctypes as C
import os
from pathlib import Path

import numpy as np
import torch

from tokennet import GLOBAL, SLOTS, ZONES

HERE = Path(__file__).resolve().parent
HAS_BF16 = "avx512_bf16" in Path("/proc/cpuinfo").read_text()
LIB = C.CDLL(str(HERE / ("libfasttoken.so" if HAS_BF16 else "libfasttoken_v4.so")))
LIB.ft_load.restype, LIB.ft_load.argtypes = C.c_void_p, [C.c_char_p, C.c_int]
LIB.ft_policy.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_void_p, C.c_void_p]
LIB.ft_free.argtypes = [C.c_void_p]


def layout():
    lay = [len(GLOBAL), *GLOBAL]
    for _, o, k, st, c in SLOTS:
        lay += [o, k, st, c]
    for own, o, k, st, by, new in ZONES:
        lay += [own, o, k, st, len(by), *by, int(new)]
    return lay


@torch.no_grad()
def weights(n):
    L = lambda m: [m.weight, m.bias]  # noqa: E731
    ts = [n.feat_in(n.features) + n.card_in(n.card.weight), *L(n.g1), *L(n.g2)]
    for m in n.state:
        ts += L(m)
    ts += [n.place, n.side, *[m.weight for m in n.zone], *L(n.mix[0]), *L(n.mix[1])]
    for b in n.blocks:
        ts += [*L(b.n1), *L(b.qkv), *L(b.out), *L(b.n2), *L(b.up), *L(b.down)]
    ts += [*L(n.norm), *L(n.v1), *L(n.v2), n.act, *L(n.act_in), n.src_in.weight, n.dst_in.weight, *L(n.hit_in), *L(n.mix[2]), *L(n.q), *L(n.k)]
    return np.concatenate([t.detach().numpy().astype(np.float32).ravel() for t in ts])


class FastPolicy:
    def __init__(self, net, threads):
        assert {k: net.cfg[k] for k in ("d", "layers", "heads", "ff")} == {"d": 256, "layers": 3, "heads": 8, "ff": 512}
        self.threads, self.p = threads, None
        self.reload(net)

    def reload(self, net):
        self.close()
        body, lay = weights(net), layout()
        f = Path("/dev/shm" if os.path.isdir("/dev/shm") else "/tmp") / f"ft_{os.getpid()}_{id(self)}.tkn"
        with open(f, "wb") as h:
            h.write(b"SWBTKN01")
            np.array([len(lay), len(body)], np.int64).tofile(h)
            np.array(lay, np.int32).tofile(h)
            body.tofile(h)
        self.p = LIB.ft_load(str(f).encode(), self.threads)
        f.unlink()
        if not self.p:
            raise RuntimeError("fasttoken を読めません（AVX-512 が要る）")

    def __call__(self, obs, mask):
        obs, m = obs.contiguous(), mask.to(torch.uint8).contiguous()
        v, lg = torch.empty(len(obs)), torch.empty(len(obs), 112)
        if LIB.ft_policy(self.p, obs.data_ptr(), m.data_ptr(), len(obs), v.data_ptr(), lg.data_ptr()):
            raise RuntimeError("手の点数の計算に失敗しました")
        return lg, v

    def close(self):
        if self.p:
            LIB.ft_free(self.p)
            self.p = None

    __del__ = close
