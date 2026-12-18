"""段階2: gen_bc.py の棋譜で方策（と価値）を模倣学習する。

    python -B train_bc.py --data /path/to/bc/data --ckpt /path/to/bc/ckpt [--epochs 10] [--batch 4096]

入力は公開観察 V4（1,792 バイト）、出力は 112 次元の行動ロジット（合法手マスクをかけて softmax）と価値（-1〜1）。
損失 = 交差エントロピー（Teacher の手）+ value_coef × 二乗誤差（局の結果）。
シャード番号が 20 の倍数のものを検証用に回す（局ごと分かれるので漏れがない）。
--ckpt に last.pt があれば続きから再開する。毎エポック last.pt を、検証の一致率が最高のとき best.pt を保存し、
学習が終わったら best.pt を bc_policy.onnx（入力 obs float32[N,1792] は 0〜255 のまま、出力 logits[N,112]・value[N]）に書き出す。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OBS = 1792
A = 112


class BCNet(nn.Module):
    def __init__(self, hidden: int = 1024, hidden2: int = 512):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(OBS, hidden), nn.ReLU(), nn.Linear(hidden, hidden2), nn.ReLU())
        self.policy = nn.Linear(hidden2, A)
        self.value = nn.Linear(hidden2, 1)

    def forward(self, obs: torch.Tensor):
        h = self.body(obs / 255.0)
        return self.policy(h), torch.tanh(self.value(h)).squeeze(-1)


def load_shards(data: str):
    """data はフォルダ1つか、カンマ区切りの複数フォルダ。"""
    files = []
    for d in str(data).split(","):
        files += sorted(glob.glob(str(Path(d.strip()) / "shard_*.npz")))
    if not files:
        raise SystemExit(f"{data} に shard_*.npz がありません。先に gen_bc.py を回してください")
    train, val = [], []
    print(f"シャードを読み込み中（{len(files)} 個）…", flush=True)
    for k, f in enumerate(files, 1):
        if k % 10 == 0:
            print(f"  {k}/{len(files)}", flush=True)
        idx = int(Path(f).stem.split("_")[1])
        with np.load(f) as z:
            part = {k: z[k] for k in ("obs", "mask", "action", "outcome")}
        (val if idx % 20 == 0 and len(files) > 1 else train).append(part)
    if not val:  # シャードが1つしかないときは末尾 5% を検証に
        p = train[0]
        cut = int(len(p["action"]) * 0.95)
        val = [{k: v[cut:] for k, v in p.items()}]
        train = [{k: v[:cut] for k, v in p.items()}]

    def cat(parts):
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    return cat(train), cat(val), len(files)


def to_tensors(d, device):
    return (torch.from_numpy(d["obs"]).to(device), torch.from_numpy(d["mask"]).to(device).bool(),
            torch.from_numpy(d["action"].astype(np.int64)).to(device), torch.from_numpy(d["outcome"].astype(np.float32)).to(device))


def masked_logits(logits, mask):
    return logits.masked_fill(~mask, -1e9)


@torch.no_grad()
def evaluate(model, data, batch):
    model.eval()
    obs, mask, act, out = data
    n = len(act)
    correct = 0
    loss_p = loss_v = 0.0
    for i in range(0, n, batch):
        lg, v = model(obs[i:i + batch].float())
        lg = masked_logits(lg, mask[i:i + batch])
        loss_p += F.cross_entropy(lg, act[i:i + batch], reduction="sum").item()
        loss_v += F.mse_loss(v, out[i:i + batch], reduction="sum").item()
        correct += (lg.argmax(-1) == act[i:i + batch]).sum().item()
    model.train()
    return {"val_acc": correct / n, "val_policy_loss": loss_p / n, "val_value_mse": loss_v / n}


def export_onnx(model, path: Path):
    model = model.cpu().eval()
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    dummy = torch.zeros(1, OBS)
    torch.onnx.export(model, (dummy,), str(path), input_names=["obs"], output_names=["logits", "value"],
                      dynamic_axes={"obs": {0: "n"}, "logits": {0: "n"}, "value": {0: "n"}}, opset_version=17, dynamo=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="棋譜フォルダ（カンマ区切りで複数可）")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--value-coef", type=float, default=0.5)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--hidden2", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patience", type=int, default=5, help="検証の一致率がこのエポック数だけ伸びなければ打ち切る（0 = 打ち切らない）")
    args = ap.parse_args()
    args.ckpt.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_np, val_np, nfiles = load_shards(args.data)
    print(f"シャード {nfiles}、学習 {len(train_np['action']):,} 局面、検証 {len(val_np['action']):,} 局面、device={device}", flush=True)
    train, val = to_tensors(train_np, device), to_tensors(val_np, device)

    model = BCNet(args.hidden, args.hidden2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = max(1, len(train[2]) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch)
    start_epoch, best, best_epoch = 0, -1.0, 0
    last = args.ckpt / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device)
        if ck["args"]["hidden"] == args.hidden and ck["args"]["hidden2"] == args.hidden2 and ck["args"]["epochs"] == args.epochs:
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
            start_epoch, best = ck["epoch"] + 1, ck["best"]
            best_epoch = ck.get("best_epoch", ck["epoch"])
            print(f"last.pt から再開: エポック {start_epoch}、これまでの最高一致率 {best:.4f}", flush=True)
        else:
            print("last.pt の設定が違うので最初から学習します", flush=True)

    history_path = args.ckpt / "history.jsonl"
    if start_epoch == 0 and history_path.exists():
        history_path.unlink()  # 最初から学習し直すときは履歴も作り直す
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        perm = torch.randperm(len(train[2]), device=device)
        tot = 0.0
        for s in range(steps_per_epoch):
            idx = perm[s * args.batch:(s + 1) * args.batch]
            lg, v = model(train[0][idx].float())
            loss_p = F.cross_entropy(masked_logits(lg, train[1][idx]), train[2][idx])
            loss_v = F.mse_loss(v, train[3][idx])
            loss = loss_p + args.value_coef * loss_v
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        stats = {"epoch": epoch, "train_loss": tot / steps_per_epoch, **evaluate(model, val, args.batch * 4), "seconds": round(time.time() - t0, 1)}
        print(f"エポック {epoch + 1}/{args.epochs}｜学習損失 {stats['train_loss']:.3f}｜検証 一致率 {stats['val_acc']:.3f}・価値誤差 {stats['val_value_mse']:.3f}｜{stats['seconds']} 秒", flush=True)
        with open(history_path, "a") as f:
            f.write(json.dumps(stats) + "\n")
        if stats["val_acc"] > best:
            best = stats["val_acc"]
            best_epoch = epoch
            torch.save({"model": model.state_dict(), "args": vars(args) | {"data": str(args.data), "ckpt": str(args.ckpt)}, "stats": stats}, args.ckpt / "best.pt")
        tmp = args.ckpt / "last.tmp.pt"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch, "best": best, "best_epoch": best_epoch,
                    "args": vars(args) | {"data": str(args.data), "ckpt": str(args.ckpt)}}, tmp)
        os.replace(tmp, last)
        if args.patience and epoch - best_epoch >= args.patience:
            print(f"検証の一致率が {args.patience} エポック伸びていないので打ち切ります（最高はエポック {best_epoch + 1}）", flush=True)
            break

    ck = torch.load(args.ckpt / "best.pt", map_location="cpu")
    final = BCNet(args.hidden, args.hidden2)
    final.load_state_dict(ck["model"])
    export_onnx(final, args.ckpt / "bc_policy.onnx")
    (args.ckpt / "bc_policy.json").write_text(json.dumps({"obs": "swb-core obs_v4 uint8[1792] as float32 0-255", "actions": A,
                                                          "hidden": [args.hidden, args.hidden2], "best": ck["stats"]}, indent=1))
    print(f"最高一致率 {best:.4f}、ONNX: {args.ckpt / 'bc_policy.onnx'}", flush=True)


if __name__ == "__main__":
    main()
