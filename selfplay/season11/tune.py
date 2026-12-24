"""新カード入りの対局（duel11.py --save）で、価値モデルを軽く学び直す。

    python -B selfplay/season11/tune.py 元.onnx 出力.onnx データ.npz... [--lr 1e-5,3e-5,1e-4] [--epochs 3] [--anchor 1.0]

局ごとに5つに分けて、学んでいない局での当たり具合（対数損失、勝敗の的中）を元のモデルと比べ、一番よい学習率で全データから作る。
どの学習率でも元よりよくならなければ、出力を書かない。--mask で一部の入力を隠せる（そのときも --anchor は隠す前の元のモデルの出力に寄せる）。--anchor は元のモデルの出力から離れすぎを抑える強さ（昔のカードの読みを壊さないため）。
"""
import argparse

import numpy as np
import onnx
import torch
from onnx import numpy_helper as H

LAYERS = (("a", "body.0"), ("b", "body.2"), ("v", "value"))


class Net(torch.nn.Module):
    def __init__(self, path):
        super().__init__()
        m = onnx.load(path)
        w = {i.name: torch.tensor(H.to_array(i).copy()) for i in m.graph.initializer}
        self.a, self.b, self.v = torch.nn.Linear(1792, 2048), torch.nn.Linear(2048, 1024), torch.nn.Linear(1024, 1)
        for name, key in LAYERS:
            layer = getattr(self, name)
            layer.weight.data, layer.bias.data = w[key + ".weight"], w[key + ".bias"]
        self.div = float(H.to_array(m.graph.node[0].attribute[0].t))

    def forward(self, x):  # tanh を通す前の価値
        x = x.float() / self.div
        return self.v(torch.relu(self.b(torch.relu(self.a(x))))).squeeze(-1)


def predict(net, x):
    with torch.no_grad():
        return torch.cat([net(x[i:i + 2048]) for i in range(0, len(x), 2048)])


def hide(net, mask):
    """mask が 0 の入力を見ないようにする（1層目の重みの列を 0 にするので、書き出したモデルにもそのまま残る）。"""
    if mask is not None:
        net.a.weight.data[:, mask == 0] = 0
    return net


def fit(path, x, y, w, old, lr, epochs, anchor, seed=0, mask=None):
    torch.manual_seed(seed)
    net = hide(Net(path), mask)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    steps, k = epochs * -(-len(x) // 256), 0
    for _ in range(epochs):
        for j in torch.randperm(len(x)).split(256):
            z = net(x[j])
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(2 * z, y[j], reduction="none") * w[j]).mean()
            loss = loss + anchor * ((torch.tanh(z) - torch.tanh(old[j])) ** 2).mean()
            for g in opt.param_groups:
                g["lr"] = lr * (1 - k / steps)
            opt.zero_grad()
            loss.backward()
            opt.step()
            hide(net, mask)
            k += 1
    return net


def score(z, y):
    return float(torch.nn.functional.binary_cross_entropy_with_logits(2 * z, y)), float(((z > 0) == (y > 0.5)).float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("out")
    ap.add_argument("data", nargs="+")
    ap.add_argument("--lr", default="1e-5,3e-5,1e-4")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--anchor", type=float, default=0.3)
    ap.add_argument("--mask", help="入力を使う(1)か隠す(0)かの .npy。実戦の state からは作れない入力（履歴など）を隠して学び直すとき")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    mask = torch.tensor(np.load(a.mask)) if a.mask else None
    xs, ys, gs, n = [], [], [], 0
    for f in a.data:
        z = np.load(f)
        xs.append(z["obs"])
        ys.append(z["win"])
        gs.append(z["game"] + n)
        n = gs[-1].max() + 1
    x, y, g = torch.tensor(np.concatenate(xs)), torch.tensor((np.concatenate(ys) + 1) / 2).float(), np.concatenate(gs)
    w = 1 / np.bincount(g)[g]
    w = torch.tensor(w / w.mean()).float()
    fold = np.random.RandomState(1).randint(0, 5, n)[g]
    old = predict(Net(a.base), x)
    base = score(old, y)
    print(f"{n}局 {len(x)}局面  元のまま 損失{base[0]:.4f} 的中{base[1]:.3f}", flush=True)
    best = None
    for lr in map(float, a.lr.split(",")):
        z = torch.zeros(len(x))
        for f in range(5):
            t, h = torch.tensor(fold != f), torch.tensor(fold == f)
            z[h] = predict(fit(a.base, x[t], y[t], w[t], old[t], lr, a.epochs, a.anchor, mask=mask), x[h])
        s = score(z, y)
        print(f"lr {lr:g}  損失{s[0]:.4f} 的中{s[1]:.3f}", flush=True)
        if best is None or s[0] < best[0]:
            best = (s[0], lr)
    if best[0] >= base[0]:
        print("元よりよくならなかったので書き出しません")
        return
    net = fit(a.base, x, y, w, old, best[1], a.epochs, a.anchor, mask=mask)
    m = onnx.load(a.base)
    new = {key + "." + part: getattr(getattr(net, name), part) for name, key in LAYERS for part in ("weight", "bias")}
    for i in m.graph.initializer:
        if i.name in new:
            i.CopyFrom(H.from_array(new[i.name].detach().numpy().astype(np.float32), i.name))
    onnx.checker.check_model(m)
    onnx.save(m, a.out)
    print(f"lr {best[1]:g} で {a.out} を作りました")


if __name__ == "__main__":
    main()
