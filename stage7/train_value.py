"""段階7: 探索 Bot 同士の対局（gen_exit.py --record-all 1）の勝敗から、価値だけを学び直す。

    python -B train_value.py --data run/round_001/data,run/round_002/data --init start.pt --out run/round_002/train

- 価値の目標は局の結果 z（+1 / −1 / 0）。mix > 0 なら (1−mix)·z + mix·（探索が選んだ手の評価 q）。検証はいつも z との誤差で比べる。
- 方策は変えない: 元のモデルの方策との KL を足して、共有している層が価値のために動いても手の選び方を保つ。
- 1 局の全局面は同じ結果を持つので、局面数のわりに覚え込みやすい。検証は局ごと（シャードごと）に分け、
  エポックより細かい間隔で検証し、重みの移動平均（EMA）がいちばん良かったところを残して早めに打ち切る。
- --sweep の設定（学習率:mix）を順に試し、検証の価値誤差がいちばん低いものを best.pt / policy.onnx にする。どれも元より良くならなければ元のまま。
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
import torch.nn.functional as F

from exit_common import CLASS_NAMES, atomic_save, export_onnx, load_model, policy_ckpt

COLS = ("obs", "mask", "action", "q", "outcome", "turn", "game", "opp_class")


def load(dirs: list[str], val_pct: int):
    """シャード名のハッシュで学習・検証を分ける（周が増えても同じシャードは同じ側）。q は選んだ手のぶんだけ残す。"""
    parts, games = {"train": [], "val": []}, {"train": 0, "val": 0}
    files = sorted(f for d in dirs for f in Path(d).glob("shard_*.npz") if not f.name.endswith(".tmp.npz"))
    for f in files:
        try:
            with np.load(f) as z:
                p = {c: z[c] for c in COLS}
                n_games = int(z["n_games"])
        except Exception as e:
            print(f"  読めないシャードを飛ばします: {f.name}（{e}）", flush=True)
            continue
        p["q"] = p["q"][np.arange(len(p["action"])), p["action"]].astype(np.float32)
        side = "val" if zlib.crc32(f.name.encode()) % 100 < val_pct else "train"
        parts[side].append(p)
        games[side] += n_games
    if not parts["val"] and len(parts["train"]) > 1:  # シャードが少なくて検証に当たらなかったとき
        parts["val"].append(parts["train"].pop())
        n = len(np.unique(parts["val"][0]["game"]))
        games["train"] -= n
        games["val"] += n
    if not parts["train"] or not parts["val"]:
        raise SystemExit(f"シャードが足りません（学習 {len(parts['train'])}・検証 {len(parts['val'])}）")
    return {s: {c: np.concatenate([p[c] for p in ps]) for c in COLS} for s, ps in parts.items()}, games


def to_device(d: dict, device) -> dict:
    return {"obs": torch.from_numpy(d["obs"]).to(device), "mask": torch.from_numpy(d["mask"]).to(device).bool(),
            "q": torch.from_numpy(d["q"]).to(device), "z": torch.from_numpy(d["outcome"].astype(np.float32)).to(device)}


def logp(lg, mask):
    return torch.log_softmax(lg.masked_fill(~mask, -1e9), 1)


@torch.no_grad()
def predict(net, d: dict, batch: int = 8192):
    net.eval()
    vs, ps = [], []
    for s in range(0, len(d["z"]), batch):
        lg, v = net(d["obs"][s:s + batch].float())
        vs.append(v)
        ps.append(logp(lg, d["mask"][s:s + batch]))
    return torch.cat(vs), torch.cat(ps)


def measure(net, d: dict, ref_logp) -> dict:
    v, lp = predict(net, d)
    kl = (ref_logp.exp() * (ref_logp.clamp(min=-30) - lp.clamp(min=-30))).sum(1).mean()
    return {"mse": F.mse_loss(v, d["z"]).item(), "sign": ((v > 0) == (d["z"] > 0)).float().mean().item(), "policy_kl": kl.item(),
            "same_move": (lp.argmax(1) == ref_logp.argmax(1)).float().mean().item()}


def train_one(start, tr: dict, va: dict, ref_va, lr: float, mix: float, args, device) -> tuple[dict, dict]:
    net = copy.deepcopy(start)
    ema = copy.deepcopy(start)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=args.weight_decay)
    n = len(tr["z"])
    target = tr["z"]
    if mix > 0:
        target = (1 - mix) * tr["z"] + mix * torch.where(torch.isnan(tr["q"]), tr["z"], tr["q"].clamp(-1, 1))
    per_epoch = max(1, n // args.batch)
    every = min(max(20, per_epoch // args.evals_per_epoch), per_epoch * args.epochs)
    decay = 1 - 1 / max(10, every)
    best, best_sd, best_step, bad, step, t0 = None, None, 0, 0, 0, time.time()
    for _ in range(args.epochs):
        perm = torch.randperm(n, device=device)
        for b in range(per_epoch):
            idx = perm[b * args.batch:(b + 1) * args.batch]
            x, m = tr["obs"][idx].float(), tr["mask"][idx]
            for g in opt.param_groups:
                g["lr"] = lr * min(1.0, (step + 1) / 100)
            net.train()
            lg, v = net(x)
            with torch.no_grad():
                ref = logp(start(x)[0], m)
            kl = (ref.exp() * (ref.clamp(min=-30) - logp(lg, m).clamp(min=-30))).sum(1).mean()
            loss = F.mse_loss(v, target[idx]) + args.policy_coef * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            step += 1
            with torch.no_grad():
                for a, p in zip(ema.parameters(), net.parameters()):
                    a.lerp_(p, 1 - decay)
            if step % every == 0:
                st = {"step": step, **measure(ema, va, ref_va)}
                if best is None or st["mse"] < best["mse"]:
                    best, best_step, bad = st, step, 0
                    best_sd = {k: t.detach().clone() for k, t in ema.state_dict().items()}
                else:
                    bad += 1
                    if bad >= args.patience:
                        break
        if bad >= args.patience:
            break
    print(f"  学習率 {lr:g}・mix {mix:g}｜検証の価値誤差 {best['mse']:.4f}（{best_step} 更新目、{step} 更新で終了）・勝敗の当たり {best['sign']:.1%}"
          f"・元と同じ手 {best['same_move']:.1%}｜{time.time() - t0:.0f} 秒", flush=True)
    return {"lr": lr, "mix": mix, **best}, best_sd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="棋譜フォルダ（カンマ区切りで複数可）")
    ap.add_argument("--init", type=Path, required=True, help="学び直す元のモデル（.pt か .onnx）")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sweep", default="3e-5:0,1e-4:0,1e-4:0.3,3e-4:0", help="試す設定（学習率:mix をカンマ区切り）")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--evals-per-epoch", type=int, default=8)
    ap.add_argument("--patience", type=int, default=8, help="検証がこの回数続けて良くならなければ打ち切る")
    ap.add_argument("--policy-coef", type=float, default=0.5, help="元の方策との KL の重み")
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--val-pct", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    raw, games = load(args.data.split(","), args.val_pct)
    tr, va = to_device(raw["train"], device), to_device(raw["val"], device)
    print(f"学習 {games['train']:,} 局・{len(tr['z']):,} 局面、検証 {games['val']:,} 局・{len(va['z']):,} 局面、device={device}", flush=True)
    start = load_model(args.init, device).eval()
    for p in start.parameters():
        p.requires_grad_(True)
    _, ref_va = predict(start, va)
    base = measure(start, va, ref_va)
    print(f"学び直す前｜検証の価値誤差 {base['mse']:.4f}・勝敗の当たり {base['sign']:.1%}", flush=True)

    runs, best, best_sd = [], None, None
    for item in args.sweep.split(","):
        lr, mix = (float(x) for x in item.split(":"))
        st, sd = train_one(start, tr, va, ref_va, lr, mix, args, device)
        runs.append(st)
        if best is None or st["mse"] < best["mse"]:
            best, best_sd = st, sd
    improved = best["mse"] < base["mse"]
    net = copy.deepcopy(start)
    if improved:
        net.load_state_dict(best_sd)

    # 場面ごとの内訳（学び直す前 → 後）
    v0, _ = predict(start, va)
    v1, _ = predict(net, va)
    e0, e1 = ((v - va["z"]).pow(2).cpu().numpy() for v in (v0, v1))
    turn, cls = raw["val"]["turn"], raw["val"]["opp_class"]
    groups = {"序盤（〜6）": turn <= 6, "中盤（7〜12）": (turn > 6) & (turn <= 12), "終盤（13〜）": turn > 12}
    groups |= {f"相手 {CLASS_NAMES[c]}": cls == c for c in sorted(set(cls.tolist())) if c in CLASS_NAMES}
    detail = {k: [round(float(e0[m].mean()), 4), round(float(e1[m].mean()), 4)] for k, m in groups.items() if m.any()}
    print("内訳（前 → 後）: " + "、".join(f"{k} {a:.3f}→{b:.3f}" for k, (a, b) in detail.items()), flush=True)

    result = {"games": games, "positions": len(tr["z"]), "before": base, "after": best if improved else base, "improved": improved,
              "runs": runs, "detail": detail}
    atomic_save(policy_ckpt(net, {"source": str(args.init), "stats": result}), args.out / "best.pt")
    export_onnx(net.cpu(), args.out / "policy.onnx")
    (args.out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{'採用' if improved else 'どの設定も良くならなかったので元のまま'}: 価値誤差 {base['mse']:.4f} → {result['after']['mse']:.4f}"
          + (f"（学習率 {best['lr']:g}・mix {best['mix']:g}）" if improved else ""), flush=True)


if __name__ == "__main__":
    main()
