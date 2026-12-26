"""モデルへ渡す追加の入力（印がついているかどうかの列）。

obs は 1 バイトの数を 255 で割って読むので、先攻・後攻の印（0/1）やターン数は 0.004〜0.04 という小さな数になり、
モデルにほとんど伝わらなかった。ここで、印は 0/1 に、小さな数は段ごとの 0/1 に開いてから渡す。
もとの obs から計算するだけなので、ONNX の入出力の形は変わらない（計算は ONNX の中に入る）。
"""
from pathlib import Path

import numpy as np
import torch


def _specs():
    eq, ge, bit = [], [], []            # (obs の位置, 値)
    EQ = lambda o, vs: eq.extend((o, v) for v in vs)  # noqa: E731
    GE = lambda o, vs: ge.extend((o, v) for v in vs)  # noqa: E731
    BIT = lambda o, bs=range(8): bit.extend((o, 1 << b) for b in bs)  # noqa: E731
    EQ(5, (0, 1)); EQ(3, (0, 1, 2)); EQ(4, (1,))
    EQ(6, range(1, 8)); EQ(7, range(1, 8))
    EQ(2, range(1, 13)); GE(2, (13, 15, 18))
    for o in (8, 9):
        GE(o, range(2, 21))
    for o in (12, 13, 14):
        GE(o, range(1, 11))
    for o in (15, 16, 17, 18):
        GE(o, (1, 2))
    for o in (19, 20):
        GE(o, (1, 3, 5, 8, 12, 16, 20, 25, 30))
    for o in (21, 22):
        GE(o, range(1, 10))
    for o in (23, 24):
        GE(o, (2, 4, 6, 8, 10, 15, 20, 30))
    for o in (25, 26, 27, 32, 33, 34, 35, 36, 37, 38, 39, 40):
        GE(o, (1, 2, 3, 5, 7, 10))
    for o in (47, 48, 49, 50, 51, 52):
        GE(o, (1,))
    for o in (54, 55, 56, 57):
        GE(o, (1, 2, 3))
    for o in (58, 59, 60, 61, 62, 63):
        GE(o, (1, 2, 3, 5, 8))
    EQ(64, range(1, 8))
    for o in (65, 66, 67):
        GE(o, (1, 2, 3))
    for o in (30, 31, 70):
        BIT(o)
    BIT(53, range(4)); BIT(1662, range(3))
    for i in range(9):                  # 手札
        o = 92 + 10 * i
        GE(o + 2, range(1, 10)); GE(o + 3, (2, 4, 6)); GE(o + 4, (2, 4, 6)); BIT(o + 5); BIT(o + 8, (4, 5, 7)); GE(o + 6, (1, 3, 6, 10))
    for i in range(10):                 # 場（自分 5・相手 5）
        o = 272 + 16 * i
        GE(o + 2, range(1, 11)); GE(o + 3, range(1, 11)); BIT(o + 5); BIT(o + 6); BIT(o + 7); BIT(o + 8); GE(o + 9, (1, 2)); GE(o + 10, (1, 2, 3, 4))
        BIT(o + 13, (5, 6)); BIT(1665 + i, range(4))
    for i in range(10):                 # クレスト
        GE(432 + 8 * i + 2, (1, 2, 3, 5)); BIT(432 + 8 * i + 6, range(6))
    for i in range(16):                 # 選択肢
        BIT(560 + 6 * i + 5, range(4))
    for a in range(1, 10):              # 手札を出すときの実際のコストと、エンハンス・エクストラPP
        GE(656 + 2 * a, range(1, 11)); BIT(656 + 2 * a + 1, range(6))
    return eq, ge, bit


EQ, GE, BIT = _specs()
# ほとんど変わらない列を除く（棋譜と自己対戦で数えて、0.5% 以上の局面で変わる列だけ残した）
COLS = np.load(Path(__file__).resolve().parent / "order2.npz")["cols"].tolist()
_n1, _n2 = len(EQ), len(EQ) + len(GE)
EQ, GE, BIT = [EQ[c] for c in COLS if c < _n1], [GE[c - _n1] for c in COLS if _n1 <= c < _n2], [BIT[c - _n2] for c in COLS if c >= _n2]
N = len(COLS)
_at = torch.tensor([o for o, _ in EQ + GE + BIT])
_v = [torch.tensor([x for _, x in q]) for q in (EQ, GE, BIT)]
_v8 = [v.byte() for v in _v]


def extra(obs):
    """obs（uint8 か、ONNX の float）→ 追加の入力 [件数, N]。uint8 のときは 0/51、float のときは 0/0.2（255 で割れば同じ）。
    1 ではなく 0.2 なのは、数百個が同時に動くので、1 だと自己対戦の揺れに振り回されやすいため。"""
    if obs.dtype == torch.uint8:
        e, g, b = obs.gather(1, _at.expand(len(obs), -1)).split([len(EQ), len(GE), len(BIT)], 1)
        return torch.cat([e == _v8[0], g >= _v8[1], (b & _v8[2]) != 0], 1).byte().mul_(51)
    e, g, b = obs[:, _at.to(obs.device)].split([len(EQ), len(GE), len(BIT)], 1)
    ve, vg, vb = (v.to(obs.device).float() for v in _v)
    b = torch.floor(b / vb)
    return torch.cat([(e == ve).float(), (g >= vg).float(), b - 2 * torch.floor(b / 2)], 1) * 0.2


def names():
    return [f"obs{o}=={v}" for o, v in EQ] + [f"obs{o}>={v}" for o, v in GE] + [f"obs{o}&{v}" for o, v in BIT]
