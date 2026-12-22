"""段階8: gen_turns.py が測った「終わり方の優劣」で、価値を学び直す。

    python -B train_turns.py --data run/data --init start.pt --out run/train

損失 = 平均の結果との二乗誤差 + pair × 同じ手番の中での差の二乗誤差 + 方策を保つ KL。
探索は同じ手番の終わり方どうしを比べて手を選ぶので、「差」を直接合わせる。
検証は手番ごと（シャードごと）に分け、次の 2 つで見る。
- 差の誤差・差の相関：同じ手番の中での、価値の差と測った差のずれ
- 選んだ終わり方の点：価値がいちばん高い終わり方を選んだときの、測った平均の結果（勝ち +1・負け −1）
"""
from __future__ import annotations

import argparse
import copy
import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from exit_common import atomic_save, export_onnx, load_model, policy_ckpt

COLS = ("obs", "mask", "value", "n", "kind", "bot", "danger", "turn", "opp_class")


def load(d: Path, val_pct: int, device):
    """(手番, kind) を 1 つの組にして番号を付け直す。"""
    parts, count = {"train": [], "val": []}, {"train": 0, "val": 0}
    files = sorted(f for f in d.glob("shard_*.npz") if not f.name.endswith(".tmp.npz"))
    for i, f in enumerate(files):
        side = "val" if zlib.crc32(f.name.encode()) % 100 < val_pct else "train"
        if len(files) < 20:  # 少ないときは確実に両方に入れる
            side = "val" if i % 5 == min(4, len(files) - 1) else "train"
        with np.load(f) as z:
            p = {c: z[c] for c in COLS}
            p["group"] = z["group"].astype(np.int64) * 2 + z["kind"] + count[side]
            count[side] = int(p["group"].max()) // 2 * 2 + 2
        parts[side].append(p)
    if not parts["train"] or not parts["val"]:
        raise SystemExit(f"シャードが足りません（{len(files)} 個）")
    out = {}
    for s, ps in parts.items():
        p = {c: np.concatenate([x[c] for x in ps]) for c in ps[0]}
        o = np.argsort(p["group"], kind="stable")
        p = {c: v[o] for c, v in p.items()}
        _, p["group"] = np.unique(p["group"], return_inverse=True)
        out[s] = {"obs": torch.from_numpy(p["obs"]).to(device), "mask": torch.from_numpy(p["mask"]).to(device).bool(),
                  "r": torch.from_numpy(p["value"]).to(device), "g": torch.from_numpy(p["group"].astype(np.int64)).to(device),
                  "kind": torch.from_numpy(p["kind"]).to(device), "bot": torch.from_numpy(p["bot"]).to(device),
                  "danger": torch.from_numpy(p["danger"]).to(device), "start": torch.from_numpy(np.r_[np.flatnonzero(np.diff(p["group"], prepend=-1)), len(p["group"])]).to(device)}
    return out["train"], out["val"], len(files)


def centered(x, g):
    """組ごとの平均を引く。"""
    k = int(g.max()) + 1
    s = torch.zeros(k, device=x.device).index_add_(0, g, x)
    c = torch.zeros(k, device=x.device).index_add_(0, g, torch.ones_like(x))
    return x - (s / c.clamp(min=1))[g]


def logp(lg, mask):
    return torch.log_softmax(lg.masked_fill(~mask, -1e9), 1)


@torch.no_grad()
def predict(net, d, batch=8192):
    net.eval()
    out = [net(d["obs"][s:s + batch].float()) for s in range(0, len(d["r"]), batch)]
    return torch.cat([v for _, v in out]), logp(torch.cat([lg for lg, _ in out]), d["mask"])


def picked(score, r, d):
    """kind 0 の組ごとに、score がいちばん高い終わり方の測った結果（自分から見た値）。kind 0 の観察は相手の手番なので符号を反転する。"""
    out = []
    st = d["start"].tolist()
    kind, s, r = d["kind"].tolist(), (-score).tolist(), (-r).tolist()
    for a, b in zip(st, st[1:]):
        if kind[a] == 0 and b - a >= 2:
            out.append(r[max(range(a, b), key=lambda i: s[i])])
    return np.array(out)


def measure(net, d, pair, ref=None) -> dict:
    v, lp = predict(net, d)
    dv, dr = centered(v, d["g"]), centered(d["r"], d["g"])
    out = {"mse": (v - d["r"]).pow(2).mean().item(), "diff_mse": (dv - dr).pow(2).mean().item(),
           "diff_corr": ((dv * dr).sum() / (dv.norm() * dr.norm()).clamp(min=1e-9)).item(), "pick": float(picked(v, d["r"], d).mean())}
    out["score"] = out["mse"] + pair * out["diff_mse"]
    if ref is not None:
        out["same_move"] = (lp.argmax(1) == ref.argmax(1)).float().mean().item()
    return out


def train_one(start, tr, va, ref, lr, args, device):
    net, ema = copy.deepcopy(start), copy.deepcopy(start)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=args.weight_decay)
    ng = len(tr["start"]) - 1
    per_epoch = max(1, ng // args.batch_groups)
    every = min(max(10, per_epoch // 4), per_epoch * args.epochs)
    decay = 1 - 1 / max(10, every)
    best, best_sd, bad, step, t0 = None, None, 0, 0, time.time()
    size = tr["start"][1:] - tr["start"][:-1]
    for _ in range(args.epochs):
        perm = torch.randperm(ng, device=device)
        for b in range(per_epoch):
            gs = perm[b * args.batch_groups:(b + 1) * args.batch_groups]
            n = size[gs]
            g = torch.repeat_interleave(torch.arange(len(gs), device=device), n)
            first = torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
            idx = tr["start"][gs][g] + torch.arange(len(g), device=device) - first
            x, m, r = tr["obs"][idx].float(), tr["mask"][idx], tr["r"][idx]
            for q in opt.param_groups:
                q["lr"] = lr * min(1.0, (step + 1) / 50)
            net.train()
            lg, v = net(x)
            with torch.no_grad():
                p0 = logp(start(x)[0], m)
            kl = (p0.exp() * (p0.clamp(min=-30) - logp(lg, m).clamp(min=-30))).sum(1).mean()
            e = v - r
            loss = e.pow(2).mean() + args.pair * centered(e, g).pow(2).mean() + args.policy_coef * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            step += 1
            with torch.no_grad():
                for a, p in zip(ema.parameters(), net.parameters()):
                    a.lerp_(p, 1 - decay)
            if step % every == 0:
                s = {"step": step, **measure(ema, va, args.pair, ref)}
                if best is None or s["score"] < best["score"]:
                    best, bad, best_sd = s, 0, {k: t.detach().clone() for k, t in ema.state_dict().items()}
                else:
                    bad += 1
                    if bad >= args.patience:
                        break
        if bad >= args.patience:
            break
    print(f"  学習率 {lr:g}｜誤差 {best['mse']:.4f}・差の誤差 {best['diff_mse']:.4f}・差の相関 {best['diff_corr']:.3f}・選んだ終わり方の点 {best['pick']:+.4f}"
          f"・元と同じ手 {best['same_move']:.1%}（{best['step']}/{step} 更新）｜{time.time() - t0:.0f} 秒", flush=True)
    return {"lr": lr, **best}, best_sd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lrs", default="3e-5,1e-4,3e-4")
    ap.add_argument("--pair", type=float, default=2.0, help="同じ手番の中での差の誤差の重み")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-groups", type=int, default=256)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--policy-coef", type=float, default=0.5)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--val-pct", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, nf = load(args.data, args.val_pct, device)
    print(f"シャード {nf}｜学習 {len(tr['r']):,} 局面・検証 {len(va['r']):,} 局面（{len(va['start']) - 1:,} 組）、device={device}", flush=True)
    start = load_model(args.init, device).eval()
    _, ref = predict(start, va)
    base = measure(start, va, args.pair)
    k0 = va["kind"] == 0
    # 目安: 探索 Bot が実際に選んだ終わり方と、測った点がいちばん高い終わり方（後者は測定のぶれで高めに出る）
    bot, top = picked(-va["bot"].float(), va["r"], va).mean(), picked(va["r"], va["r"], va).mean()
    print(f"学び直す前｜誤差 {base['mse']:.4f}・差の誤差 {base['diff_mse']:.4f}・差の相関 {base['diff_corr']:.3f}・選んだ終わり方の点 {base['pick']:+.4f}"
          f"（探索 Bot の選択 {bot:+.4f}・測った中の最善 {top:+.4f}）", flush=True)
    runs, best, sd = [], None, None
    for lr in (float(x) for x in args.lrs.split(",")):
        s, d = train_one(start, tr, va, ref, lr, args, device)
        runs.append(s)
        if best is None or s["score"] < best["score"]:
            best, sd = s, d
    improved = best["score"] < base["score"]
    net = copy.deepcopy(start)
    if improved:
        net.load_state_dict(sd)
    # 脅威の場面: 終えた直後の相手の手番で倒されることがある局面だけの誤差
    v0, v1 = predict(start, va)[0], predict(net, va)[0]
    danger = {}
    for name, m in (("次の相手の手番で倒されうる局面", k0 & (va["danger"] >= 0.1)), ("それ以外の終わり方", k0 & (va["danger"] < 0.1)), ("相手が返したあと", ~k0)):
        if m.any():
            danger[name] = {"count": int(m.sum()), "before": round((v0 - va["r"])[m].pow(2).mean().item(), 4), "after": round((v1 - va["r"])[m].pow(2).mean().item(), 4)}
    print("場面ごとの誤差（前 → 後）: " + "、".join(f"{k} {x['before']:.3f}→{x['after']:.3f}（{x['count']:,}）" for k, x in danger.items()), flush=True)
    a, b = picked(v0, va["r"], va), picked(v1, va["r"], va)
    gain, se = float((b - a).mean()), float((b - a).std() / max(1, len(a)) ** 0.5)
    result = {"positions": len(tr["r"]), "before": base, "after": best if improved else base, "improved": improved, "runs": runs, "by_scene": danger,
              "pick_gain": gain, "pick_gain_se": se, "bot_pick": float(bot), "best_possible": float(top)}
    atomic_save(policy_ckpt(net, {"source": str(args.init), "stats": result}), args.out / "best.pt")
    export_onnx(net.cpu(), args.out / "policy.onnx")
    (args.out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print((f"採用（学習率 {best['lr']:g}）" if improved else "どの設定も良くならなかったので元のまま") + f"｜終わり方の選び方の改善 {gain:+.4f} ± {se:.4f}（1 手番あたり、勝ち +1・負け −1）", flush=True)


if __name__ == "__main__":
    main()
