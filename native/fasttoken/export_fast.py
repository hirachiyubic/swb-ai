"""Transformer（policy.pt）を、fasttoken.c が読む 1 つのファイルにする。

    python -B export_fast.py policy.pt value.tkn [tokennet.py のあるフォルダ] [--policy]

重みは fp32 のまま入れる（bf16 への丸めは読み込むときに行う）。同じ作りの新しい重みは、これで書き出して差し替えるだけでよい。
--policy を付けると、手の点数（ft_policy）に要る重みも入れる。形勢判断（ft_value）にもそのまま使える。
"""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def export(src, out, net_dir=HERE, policy=False):
    sys.path.insert(0, str(net_dir))
    from tokennet import GLOBAL, SLOTS, ZONES, load
    ck = torch.load(src, map_location="cpu", weights_only=False)
    want = {"d": 256, "layers": 3, "heads": 8, "ff": 512}
    got = {k: ck["cfg"][k] for k in want}
    if got != want:
        raise SystemExit(f"大きさが違うので使えません: {got}（必要: {want}）")
    n = load(ck).float().eval()
    L = lambda m: [m.weight, m.bias]  # noqa: E731
    with torch.no_grad():
        ts = [n.feat_in(n.features) + n.card_in(n.card.weight), *L(n.g1), *L(n.g2)]
        for m in n.state:
            ts += L(m)
        ts += [n.place, n.side, *[m.weight for m in n.zone], *L(n.mix[0]), *L(n.mix[1])]
        for b in n.blocks:
            ts += [*L(b.n1), *L(b.qkv), *L(b.out), *L(b.n2), *L(b.up), *L(b.down)]
        ts += [*L(n.norm), *L(n.v1), *L(n.v2)]
        if policy:
            ts += [n.act, *L(n.act_in), n.src_in.weight, n.dst_in.weight, *L(n.hit_in), *L(n.mix[2]), *L(n.q), *L(n.k)]
        body = np.concatenate([t.detach().numpy().astype(np.float32).ravel() for t in ts])
    if not np.isfinite(body).all():
        raise SystemExit("重みに NaN か無限大があります")
    # 観察の読み方（枠と領域の位置）が fasttoken.c と同じかは、読み込むときに確かめる
    lay = [len(GLOBAL), *GLOBAL]
    for _, o, k, st, c in SLOTS:
        lay += [o, k, st, c]
    for own, o, k, st, by, new in ZONES:
        lay += [own, o, k, st, len(by), *by, int(new)]
    with open(out, "wb") as f:
        f.write(b"SWBTKN01")
        np.array([len(lay), len(body)], np.int64).tofile(f)
        np.array(lay, np.int32).tofile(f)
        body.tofile(f)
    return len(body)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--policy"]
    print("書き出しました:", args[1], export(*args[:3], policy="--policy" in sys.argv), "個")
