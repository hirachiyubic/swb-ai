"""段階4: gen_exit.py の棋譜（探索が選んだ手と手ごとの評価）から、方策と価値を学ぶ。

    python -B train_exit.py --data run/iter_002/data,run/iter_001/data --init run/iter_001/model.pt --out run/iter_002/train \
        [--epochs 12] [--batch 1024] [--lr 3e-4] [--patience 3] [--temp 0.1] [--value-mix 0.0]

- 方策：探索の手ごとの評価 q を softmax(q / temp) にした分布を目標にした交差エントロピー（AlphaZero の訪問回数分布の代わり）。
  q が1手ぶんしかない局面は、選んだ手の one-hot。--hard 1 なら常に選んだ手の one-hot（段階2の BC と同じ）。
- 価値：局の結果 z（+1 / −1 / 0）への二乗誤差。--value-mix λ > 0 なら (1−λ)·z + λ·（選んだ手の q）を目標にする。
- --init のネットから続けて学習する（ネットの形も --init に合わせる）。検証の損失が一番低いエポックを best.pt に保存し、ONNX も書き出す。
- 検証は 20 シャードに 1 つ（シャードが少なければ末尾 5%）。
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from exit_common import A, OBS, atomic_save, export_onnx, load_model, net_dims, policy_ckpt


def load_data(dirs: list[str], max_samples: int):
    files = []
    for d in dirs:
        files += sorted(f for f in glob.glob(str(Path(d) / "shard_*.npz")) if not f.endswith(".tmp.npz"))
    if not files:
        raise SystemExit(f"{dirs} に shard_*.npz がありません。先に gen_exit.py を回してください")
    parts = {"train": [], "val": []}
    for k, f in enumerate(files):
        try:
            with np.load(f) as z:
                p = {c: z[c] for c in ("obs", "mask", "action", "q", "outcome")}
        except Exception as e:
            print(f"  読めないシャードを飛ばします: {f}（{e}）", flush=True)
            continue
        parts["val" if (k % 20 == 7 and len(files) >= 20) else "train"].append(p)
    cat = lambda ps: {c: np.concatenate([p[c] for p in ps]) for c in ps[0]}  # noqa: E731
    train = cat(parts["train"])
    if parts["val"]:
        val = cat(parts["val"])
    else:
        n = len(train["action"])
        cut = int(n * 0.95)
        val = {c: v[cut:] for c, v in train.items()}
        train = {c: v[:cut] for c, v in train.items()}
    if max_samples and len(train["action"]) > max_samples:  # 新しいものを優先（dirs の先頭が新しい前提）
        train = {c: v[:max_samples] for c, v in train.items()}
    return train, val, len(files)


def targets(q: torch.Tensor, action: torch.Tensor, outcome: torch.Tensor, temp: float, hard: bool, value_mix: float):
    """q: [B,112] float（評価していない手は NaN）→ 方策の目標分布 [B,112] と価値の目標 [B]。"""
    have = ~torch.isnan(q)
    onehot = F.one_hot(action, A).float()
    if hard:
        pi = onehot
    else:
        logits = torch.where(have, q / temp, torch.full_like(q, -1e9))
        pi = torch.softmax(logits, 1)
        use_soft = (have.sum(1) >= 2)[:, None]
        pi = torch.where(use_soft, pi, onehot)
    z = outcome.float()
    if value_mix > 0:
        qa = q.gather(1, action[:, None]).squeeze(1)
        qa = torch.where(torch.isnan(qa), z, qa.clamp(-1, 1))
        z = (1 - value_mix) * z + value_mix * qa
    return pi, z


def batches(data: dict, idx: np.ndarray, device):
    o = torch.from_numpy(data["obs"][idx]).to(device, non_blocking=True).float()
    m = torch.from_numpy(data["mask"][idx]).to(device, non_blocking=True).bool()
    a = torch.from_numpy(data["action"][idx].astype(np.int64)).to(device)
    q = torch.from_numpy(data["q"][idx].astype(np.float32)).to(device)
    z = torch.from_numpy(data["outcome"][idx]).to(device)
    return o, m, a, q, z


def losses(net, o, m, a, q, z, args):
    pi, vt = targets(q, a, z, args.temp, bool(args.hard), args.value_mix)
    lg, v = net(o)
    logp = torch.log_softmax(lg.masked_fill(~m, -1e9), 1)
    lp = -(pi * logp.clamp(min=-30)).sum(1).mean()
    lv = F.mse_loss(v, vt)
    acc = (logp.argmax(1) == a).float().mean()
    return lp, lv, acc


@torch.no_grad()
def evaluate(net, data: dict, args, device) -> dict:
    net.eval()
    n = len(data["action"])
    tot = {"policy": 0.0, "value": 0.0, "acc": 0.0}
    for s in range(0, n, args.batch * 4):
        idx = np.arange(s, min(n, s + args.batch * 4))
        lp, lv, acc = losses(net, *batches(data, idx, device), args)
        for k, x in zip(tot, (lp, lv, acc)):
            tot[k] += x.item() * len(idx)
    return {f"val_{k}": v / max(1, n) for k, v in tot.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="棋譜フォルダ（カンマ区切りで複数可。先頭ほど新しい）")
    ap.add_argument("--init", type=Path, required=True, help="続きから学習するネット（.pt か .onnx）")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--patience", type=int, default=3, help="検証の損失がこのエポック数だけ良くならなければ打ち切る（0 = 打ち切らない）")
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--value-coef", type=float, default=1.0)
    ap.add_argument("--temp", type=float, default=0.1, help="探索の評価 q を方策の目標にするときの温度（小さいほど最善手に集中）")
    ap.add_argument("--hard", type=int, default=0, help="1 = 選んだ手の one-hot を目標にする")
    ap.add_argument("--value-mix", type=float, default=0.0, help="価値の目標に探索の評価を混ぜる割合（0 = 局の結果だけ）")
    ap.add_argument("--max-samples", type=int, default=0, help="学習に使う局面数の上限（0 = 全部）")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True

    t0 = time.time()
    train, val, nfiles = load_data(args.data.split(","), args.max_samples)
    n = len(train["action"])
    print(f"シャード {nfiles}、学習 {n:,} 局面、検証 {len(val['action']):,} 局面（{time.time() - t0:.0f} 秒）、device={device}", flush=True)
    net = load_model(args.init, device)
    h, h2 = net_dims(net)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = max(1, n // args.batch) * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))

    base = evaluate(net, val, args, device)
    print(f"学習前｜検証 方策損失 {base['val_policy']:.4f}・価値誤差 {base['val_value']:.4f}・探索の手との一致率 {base['val_acc']:.3f}", flush=True)
    hist = [{"epoch": 0, **base}]
    best = base["val_policy"] + args.value_coef * base["val_value"]
    atomic_save(policy_ckpt(net, {"source": str(args.init), "stats": base}), args.out / "best.pt")
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        net.train()
        te = time.time()
        perm = rng.permutation(n)
        tot = [0.0, 0.0, 0.0]
        nb = n // args.batch
        for b in range(nb):
            idx = np.sort(perm[b * args.batch:(b + 1) * args.batch])
            lp, lv, acc = losses(net, *batches(train, idx, device), args)
            loss = lp + args.value_coef * lv
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot[0] += lp.item(); tot[1] += lv.item(); tot[2] += acc.item()
        st = {"epoch": epoch, "train_policy": tot[0] / max(1, nb), "train_value": tot[1] / max(1, nb), "train_acc": tot[2] / max(1, nb),
              **evaluate(net, val, args, device), "seconds": round(time.time() - te, 1)}
        hist.append(st)
        score = st["val_policy"] + args.value_coef * st["val_value"]
        mark = ""
        if score < best:
            best, best_epoch, mark = score, epoch, "（最良）"
            atomic_save(policy_ckpt(net, {"source": str(args.init), "stats": st}), args.out / "best.pt")
        print(f"エポック {epoch}/{args.epochs}｜検証 方策損失 {st['val_policy']:.4f}・価値誤差 {st['val_value']:.4f}・一致率 {st['val_acc']:.3f}"
              f"｜{st['seconds']} 秒{mark}", flush=True)
        if args.patience and epoch - best_epoch >= args.patience:
            print(f"検証の損失が {args.patience} エポック良くならないので打ち切ります", flush=True)
            break
    (args.out / "history.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "hist": hist, "best_epoch": best_epoch,
                                                        "samples": n, "dims": [h, h2]}, ensure_ascii=False, indent=1))
    final = load_model(args.out / "best.pt", "cpu")
    export_onnx(final, args.out / "policy.onnx")
    print(f"一番よかったのはエポック {best_epoch}（0 = 学習前のまま）。{args.out / 'best.pt'}・{args.out / 'policy.onnx'}", flush=True)


if __name__ == "__main__":
    main()
