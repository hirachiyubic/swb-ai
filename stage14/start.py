"""段階14 を始めるモデルを Drive から選んで、--out に写す（--out があれば何もしない）。

いちばん先まで学習したものを使う：段階13、段階12（途中で切れていても、最後の保存から）、段階12 でまとめたモデル、段階11 の結果。
対局数と更新回数は 0 に戻す（学習率と、新しい手を試す強さを、1億局かけて下げ直すため）。
"""
import argparse
import glob
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def tool(name):
    for d in (HERE, HERE.parent / "stage11", HERE.parent / "stage12"):
        if (d / name).exists():
            return str(d / name)
    raise FileNotFoundError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--swb", type=Path, required=True)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    x = ap.parse_args()
    if x.out.exists():
        print("続きから始めます（始めのモデルは選び済み）")
        return
    ck = None
    for label, name in (("段階13", "set11_v3/policy_latest.pt"), ("段階12", "set11_v2/policy_latest.pt"), ("段階12 でまとめたモデル", "set11_v2/merged.pt")):
        f = x.swb / "ppo" / name
        if f.exists():
            try:
                ck = torch.load(f, map_location="cpu", weights_only=False)
            except Exception as e:  # 保存の途中で切れて壊れているとき
                print(f"※ {f} が読めないので、次の候補を探します（{type(e).__name__}）")
                continue
            print(f"始めるモデル: {label}（{f}、{time.strftime('%m/%d %H:%M', time.gmtime(f.stat().st_mtime + 9 * 3600))} 保存、通算 {ck.get('games', 0) / 1e6:.1f}M 局）")
            break
    if ck is None:
        onnx = sorted(glob.glob(f"{x.swb}/results/stage11_set11_v1_*.onnx"))[-1:] + [p for d in ("models", ".", "..") if (p := str(x.swb / d / "set11_v1_20261223.onnx")) and os.path.exists(p)]
        if not onnx:
            raise SystemExit("始めるモデルが見つかりません。プロジェクトの models/ から set11_v1_20261223.onnx を落として、Drive の swb/models/ に置いてください")
        tmp = str(x.out) + ".onnx.pt"
        subprocess.run([sys.executable, "-B", tool("export.py"), onnx[0], tmp], check=True)
        subprocess.run([sys.executable, "-B", tool("card_net.py"), tmp, tmp + "2", "--bundle", str(x.bundle)], check=True)
        ck = torch.load(tmp + "2", map_location="cpu", weights_only=False)
        os.remove(tmp)
        os.remove(tmp + "2")
        print(f"始めるモデル: 段階11 の結果（{onnx[0]}）")
    if ck.get("arch") != "card":
        raise SystemExit("始めるモデルに、カードを見分ける部品（段階12）が入っていません")
    tmp = str(x.out) + ".tmp"
    torch.save({k: ck[k] for k in ("arch", "model", "args")}, tmp)
    os.replace(tmp, x.out)


if __name__ == "__main__":
    main()
