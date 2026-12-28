"""速い版と元のモデル（PyTorch fp32）の形勢判断を比べる。

    python -B check.py policy.pt value.tkn <tokennet.py のあるフォルダ> [局面.npz（x = uint8[N,1792]）]

局面を渡さないと、でたらめな観察（空の枠・範囲の外の番号・トークンが多い局面も入る）だけで確かめる。
"""
import sys

import numpy as np
import torch

from fasttoken import Fast

pt, tkn, net_dir = sys.argv[1:4]
sys.path.insert(0, net_dir)
from tokennet import load  # noqa: E402

net = load(torch.load(pt, map_location="cpu", weights_only=False)).eval()
fast = Fast(tkn)


def ref(x):
    with torch.inference_mode():
        return torch.cat([net(t, torch.zeros(len(t), 112, dtype=torch.bool), 32)[1] for t in torch.from_numpy(x).split(128)]).numpy()


def show(name, x):
    a, b = fast(x), ref(x)
    d = np.abs(a - b)
    print(f"{name}: {len(x)} 局面、ずれ 平均 {d.mean():.5f} 最大 {d.max():.5f}（価値のばらつき {b.std():.3f}）", flush=True)
    one = np.concatenate([Fast(tkn)(r[None]) for r in x[:4]])  # 1 局面ずつ、空の表から
    assert np.array_equal(one, a[:4]), "まとめ方で答えが変わりました"
    assert np.isfinite(a).all()


rng = np.random.default_rng(0)
noise = [np.where(rng.random((64, 1792)) < p, rng.integers(0, 256, (64, 1792)), 0).astype(np.uint8) for p in (0, .02, .3, 1)]
small = [np.where(rng.random((64, 1792)) < p, rng.integers(0, 12, (64, 1792)), 0).astype(np.uint8) for p in (.1, 1)]
show("でたらめな観察", np.concatenate(noise + small))
if len(sys.argv) > 4:
    x = np.load(sys.argv[4])["x"]
    show("実際の局面", x[rng.permutation(len(x))[:2048]])
