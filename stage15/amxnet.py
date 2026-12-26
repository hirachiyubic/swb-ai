"""amx.c を Python から使う部品。AMX-BF16 の無いマシンでは OK = False（fastnet.py が PyTorch の計算を使う）。"""
import ctypes
import glob
import os
from pathlib import Path

import torch

P, L = ctypes.c_void_p, ctypes.c_long
HERE = Path(__file__).resolve().parent


class In(ctypes.Structure):
    _fields_ = [("S", L), ("idx", P), ("nu", L), ("u8", P * 2), ("uld", L * 2), ("un", L * 2),
                ("tab", P), ("tok", P), ("tw", L), ("ns", L), ("k", L), ("nb", L), ("bl", P), ("back", L)]


def _load():
    try:
        flags = Path("/proc/cpuinfo").read_text()
        if os.environ.get("NO_AMX") or not all(f in flags for f in ("amx_bf16", "amx_tile", "avx512_bf16")):
            return None
        ctypes.CDLL(glob.glob(os.path.dirname(torch.__file__) + "/lib/libgomp*")[0], mode=ctypes.RTLD_GLOBAL)
        lib = ctypes.CDLL(str(HERE / "libamx.so"))
        if lib.amx_init():
            return None
        lib.flush_tiny()
        lib.huge.argtypes, lib.huge.restype = [ctypes.c_size_t], P
        lib.pack_fwd.argtypes = [P, L, L, L, L, L, P]
        lib.pack_bwd.argtypes = [P, L, L, L, P]
        lib.order.argtypes = [P, L, L, L, P, P]
        lib.mlp_fwd.argtypes = [P, L, L, P, P, P, P, P, P, P, P, P]
        lib.mlp_bwd.argtypes = [P, L, L, P, P, P, P, P, L, P, P, P, P, L, P, P, P, P, P, P, P, L, P]
        lib.last_col.argtypes, lib.last_col.restype = [P, L, L, L], L
        lib.pick.argtypes = [L, L, P, P, P, P, P]
        lib.lin_fwd.argtypes = [L, L, L, P, P, P]
        lib.lin_bwd.argtypes = [L, L, L, P, P, P, P, P, P, P]
        return lib
    except (OSError, IndexError):
        return None


LIB = _load()
OK = LIB is not None
_bufs = {}


def buf(name, n, dtype=torch.uint8):
    """64 バイト境界の、使い回す場所。"""
    size = n * torch.empty(0, dtype=dtype).element_size()
    if name not in _bufs or len(_bufs[name]) < size:
        _bufs[name] = huge(int(size * 1.1) + 64)
    return _bufs[name][:size].view(dtype)


def huge(n):
    """2MB ページの場所（返さない。数回で大きさが決まる所にだけ使う）。"""
    return torch.frombuffer((ctypes.c_uint8 * n).from_address(LIB.huge(n)), dtype=torch.uint8)


def st(n):
    """amx.c の st と同じ：n 列を 32 列ずつのタイルにしたときの、行の間隔（バイト）。"""
    return ((n + 511) // 512 | 1) * 16 * 1024


def up(n, m=32):
    return (n + m - 1) // m * m


def ptrs(ts):
    return (P * len(ts))(*[t.data_ptr() for t in ts])


def longs(v):
    return (L * len(v))(*v)


def make_in(S, idx, u8, un, cards=None):
    """u8 = 0〜255 の入力の行列、un = 使う列の数（32 の倍数）。cards = (table, tok, ns, k, bag_c)"""
    q = In(S=S, idx=None if idx is None else idx.data_ptr(), nu=len(u8), u8=(P * 2)(*[t.data_ptr() for t in u8]),
           uld=(L * 2)(*[t.shape[1] for t in u8]), un=(L * 2)(*un))
    q.keep = (idx, u8, cards)
    if cards:
        table, tok, ns, k, bl = cards
        q.tab, q.tok, q.tw, q.ns, q.k, q.nb, q.bl = table.data_ptr(), tok.data_ptr(), tok.shape[1], ns, k, len(bl), ctypes.addressof(bl)
    return q


def last_col(x):
    return LIB.last_col(x.data_ptr(), x.stride(0), *x.shape)  # x は 0〜255 の行列


def pick(logits, mask, gen):
    """打てる手の中から確率どおりに 1 手選ぶ。(手, その対数確率)"""
    n, a = logits.shape
    u, act, lp = torch.rand(n, generator=gen), torch.empty(n, dtype=torch.long), torch.empty(n)
    LIB.pick(n, a, logits.data_ptr(), mask.contiguous().data_ptr(), u.data_ptr(), act.data_ptr(), lp.data_ptr())
    return act, lp


def order(tok, ns, idx=None):
    """空の枠が集まる順に並べた行の番号（amx.c の order）。"""
    n = len(tok) if idx is None else len(idx)
    out = torch.empty(n, dtype=torch.long)
    LIB.order(tok.data_ptr(), tok.shape[1], ns, n, None if idx is None else idx.data_ptr(), out.data_ptr())
    return out


def lin(x, w, b):
    """x @ w + b。w は pack の結果（推論だけ）。"""
    out = torch.empty(len(x), len(b))
    LIB.lin_fwd(len(x), x.shape[1], len(b), x.data_ptr(), w.data_ptr(), out.data_ptr())
    return out.add_(b)


def pack(ws, out=None):
    """重みの区切り ws（行の数は同じ、列は 32 の倍数）を 1 つの B の形に。"""
    h, k = ws[0].shape[0], sum(w.shape[1] for w in ws)
    if out is None:
        out = torch.empty(h // 16 * st(k) + 64, dtype=torch.uint8)
        out = out[-out.data_ptr() % 64:]
    at = 0
    for w in ws:
        LIB.pack_fwd(w.data_ptr(), w.stride(0), h, w.shape[1], at // 32, st(k) // 1024, out.data_ptr())
        at += w.shape[1]
    return out


def forward(q, w1, b1, w2, b2, keep=None):
    """w1・w2 は pack の結果。keep = 学習のときの名前（微分で使う途中の値を残す）"""
    h1, h2 = len(b1), len(b2)
    out = torch.empty(q.S, h2)
    k = q.un[0] + (q.un[1] if q.nu > 1 else 0) + ((q.nb + q.k) * 32 if q.tab else 0)
    s = up(q.S)
    save = [buf(keep + "x", k // 16 * st(s)), buf(keep + "h", h1 // 16 * st(s)), buf(keep + "m", q.S * h1 // 8), buf(keep + "z", s // 32 * (k // 32))] if keep else []
    b1, b2 = b1.contiguous(), b2.contiguous()
    LIB.mlp_fwd(ctypes.addressof(q), h1, h2, w1.data_ptr(), b1.data_ptr(), w2.data_ptr(), b2.data_ptr(), out.data_ptr(),
                *([t.data_ptr() for t in save] or [None] * 4))
    return out, save


class Mlp(torch.autograd.Function):
    """b1・b2・table を通して PyTorch の微分につなぐ。重み（ws・w2）の勾配は、それぞれの .grad へ直接書く。"""

    @staticmethod
    def forward(ctx, b1, b2, table, name, q, ws, gs, w2, g2):
        wp = pack(ws, buf(name + "w1", len(b1) // 16 * st(sum(w.shape[1] for w in ws))))
        w2p = pack([w2], buf(name + "w2", len(b2) // 16 * st(len(b1))))
        out, ctx.save = forward(q, wp, b1, w2p, b2, name)
        ctx.a = name, q, ws, gs, w2, g2, len(b1), len(b2)
        ctx.out = out.detach()
        ctx.tab = None if table is None else table.shape
        return out

    @staticmethod
    def backward(ctx, d):
        name, q, ws, gs, w2, g2, h1, h2 = ctx.a
        x, h, m, z = ctx.save
        s, d = up(q.S), d.contiguous()
        w2b, w1b, e, gt = buf(name + "w2b", h1 // 16 * st(h2)), None, 0, None
        LIB.pack_bwd(w2.data_ptr(), w2.stride(0), h2, h1, w2b.data_ptr())
        if ctx.tab:
            e, gt = ws[-1].shape[1], torch.empty(ctx.tab)
            w1b = buf(name + "w1b", e // 16 * st(h1))
            LIB.pack_bwd(ws[-1].data_ptr(), ws[-1].stride(0), h1, e, w1b.data_ptr())
        gb1, gb2 = torch.empty(h1), torch.empty(h2)
        ld, n = longs([g.stride(0) for g in gs]), longs([g.shape[1] for g in gs])
        ptr = lambda t: None if t is None else t.data_ptr()  # noqa: E731
        LIB.mlp_bwd(ctypes.addressof(q), h1, h2, d.data_ptr(), ctx.out.data_ptr(), m.data_ptr(), w2b.data_ptr(), ptr(w1b), e, x.data_ptr(), h.data_ptr(),
                    buf(name + "d1", h1 // 16 * st(s)).data_ptr(), buf(name + "d2", h2 // 16 * st(s)).data_ptr(), len(gs), ptrs(gs), ld, n, g2.data_ptr(),
                    gb1.data_ptr(), gb2.data_ptr(), ptr(gt), ctx.tab[0] if ctx.tab else 0, z.data_ptr())
        return gb1, gb2, gt, None, None, None, None, None, None


class Lin(torch.autograd.Function):
    """x @ w（学習用、bf16）。重みの勾配は g へ直接書く。列・行の数は 32 の倍数。"""

    @staticmethod
    def forward(ctx, x, w, g, name):
        ctx.x, ctx.w, ctx.g, ctx.name = x.detach().contiguous(), w, g, name
        out = torch.empty(len(x), len(w))
        LIB.lin_fwd(len(x), x.shape[1], len(w), ctx.x.data_ptr(), pack([w], buf(name + "w", len(w) // 16 * st(x.shape[1]))).data_ptr(), out.data_ptr())
        return out

    @staticmethod
    def backward(ctx, d):
        x, w, n, d = ctx.x, ctx.w, ctx.name, d.contiguous()
        (S, H), O, s = x.shape, len(w), up(len(x))
        wb, dx = buf(n + "wb", H // 16 * st(O)), torch.empty(S, H)
        LIB.pack_bwd(w.data_ptr(), w.stride(0), O, H, wb.data_ptr())
        LIB.lin_bwd(S, H, O, x.data_ptr(), d.data_ptr(), wb.data_ptr(), buf("hx", H // 16 * st(s)).data_ptr(), buf("hd", O // 16 * st(s)).data_ptr(), ctx.g.data_ptr(), dx.data_ptr())
        return dx, None, None, None


class Heads(torch.autograd.Function):
    """最後の層をまとめて掛ける（バイアスなし）。exact の重みは fp32 のまま（手の確率は正確に）、rough は bf16。微分はどちらも bf16。"""

    @staticmethod
    def forward(ctx, x, exact, rough, grads):
        ctx.x, ctx.w, ctx.g = x.detach().contiguous(), [*exact, rough], grads
        w = torch.cat(exact)
        a = torch.nn.functional.linear(ctx.x, w)
        b = torch.empty(len(x), len(rough))
        LIB.lin_fwd(len(x), x.shape[1], len(rough), ctx.x.data_ptr(), pack([rough], buf("hw", len(rough) // 16 * st(x.shape[1]))).data_ptr(), b.data_ptr())
        return (*a.split([len(e) for e in exact], 1), b)

    @staticmethod
    def backward(ctx, *ds):
        x, sizes = ctx.x, [len(w) for w in ctx.w]
        (S, H), n = x.shape, sum(sizes)
        O, s = up(n), up(len(x))
        d, w = torch.zeros(S, O), torch.zeros(O, H)
        torch.cat(ds, 1, out=d[:, :n]) if n == O else d[:, :n].copy_(torch.cat(ds, 1))
        torch.cat(ctx.w, out=w[:n])
        wb, g, dx = buf("hwb", H // 16 * st(O)), torch.empty(O, H), torch.empty(S, H)
        LIB.pack_bwd(w.data_ptr(), H, O, H, wb.data_ptr())
        LIB.lin_bwd(S, H, O, x.data_ptr(), d.data_ptr(), wb.data_ptr(), buf("hx", H // 16 * st(s)).data_ptr(), buf("hd", O // 16 * st(s)).data_ptr(), g.data_ptr(), dx.data_ptr())
        for a, b in zip(ctx.g, g[:n].split(sizes)):
            a.copy_(b)
        return dx, None, None, None
