"""trunk.c の答えと勾配が PyTorch（fp32）と同じかを確かめ、速さを測る。

    python -B check_trunk.py policy.pt obs.pt      # obs.pt = (obs uint8[N,1792], mask bool[N,112])
    TRUNK_LIB=libtrunk_emu.so ...                  # AMX のない機械で、AMX の道の計算を確かめる
"""
import sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokennet import load
import fasttrunk
torch.set_num_threads(4)
net = load(torch.load(sys.argv[1], map_location="cpu", weights_only=False))
O, M = torch.load(sys.argv[2])
fast = fasttrunk.FastNet(net)
print("AMX" if fasttrunk.LIB.tr_amx() else "AVX-512")


def loss(lg, v, m):
    lp = torch.log_softmax(lg, 1)
    w = torch.sin(torch.arange(len(v)).float())
    return (lp.masked_fill(~m, 0).sum(1) * w).mean() + (v * w.cos()).mean()


o, m = O[:200], M[:200].clone(); m[150:] = False
gs = []
for f in (lambda: net(o, m, 128), lambda: fast(o, m)):
    net.zero_grad(); lg, v = f(); loss(lg, v, m).backward()
    gs.append((lg.detach(), v.detach(), {k: p.grad.clone() for k, p in net.named_parameters() if p.grad is not None}))
a, b = gs
print(f"手の点数の差 最大 {(a[0] - b[0]).abs().max():.2e}、価値の差 最大 {(a[1] - b[1]).abs().max():.2e}")
bad = {k: ((a[2][k] - b[2][k]).norm() / (a[2][k].norm() + 1e-12)).item() for k in a[2]}
print("勾配の差（大きさの比）最大:", sorted(((round(x, 6), k) for k, x in bad.items()), reverse=True)[:4])
with torch.no_grad():
    print(f"順方向だけの道の差 {(fast(o, m)[0] - b[0]).abs().max():.2e}")
if "emu" in fasttrunk.LIB._name:
    sys.exit()
for name, f in (("PyTorch", lambda o, m: net(o, m, 128)), ("trunk.c", fast)):
    n = 2048 if name == "PyTorch" else 4096
    for grad in (0, 1):
        t = time.time()
        for i in range(0, n, 512):
            with torch.set_grad_enabled(bool(grad)):
                lg, v = f(O[i:i + 512], M[i:i + 512])
            if grad:
                loss(lg, v, M[i:i + 512]).backward()
        print(f"{name} {'順＋逆' if grad else '順だけ'} 毎秒 {n / (time.time() - t):.0f} 局面")
