"""2 つのモデルを直接戦わせる（探索なし）。両方が同じ一覧からデッキを引く。

    python -B duel.py --core core11 --decks set11_decks.json --kinds new,variant --a 学習後.pt --b 学習前.pt --games 4000
"""
import argparse
import json
import os
import random
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "stage3"):
    if (p / "train_ppo.py").exists():
        sys.path.insert(0, str(p))
        break
from train_ppo import Decks, head_to_head, load_net, sc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=Path, required=True)
    ap.add_argument("--decks", type=Path, required=True)
    ap.add_argument("--kinds", default="new,variant")
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--games", type=int, default=4000)
    ap.add_argument("--out", type=Path)
    x = ap.parse_args()
    sc.load_bundle(str((x.core / "data" / "bundle.json").resolve()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = [d for d in json.loads(x.decks.read_text(encoding="utf-8"))["decks"] if d["kind"] in x.kinds.split(",")]
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as fh:
        json.dump({"decks": rows}, fh)
    decks = Decks(Path(fh.name), "", "uniform", 1.0, random.Random(3), Path(fh.name))
    os.unlink(fh.name)
    decks.weights = decks.my_weights  # 相手の席も同じ割合（クラス均等）で引く
    r = head_to_head(load_net(x.a, device).eval(), load_net(x.b, device).eval(), decks, x.games, os.cpu_count(), 4242, device)
    r["stderr"] = (r["win_rate"] * (1 - r["win_rate"]) / max(1, r["games"])) ** 0.5
    print(f"{x.a.stem} 対 {x.b.stem}（{x.kinds}）: {r['win_rate']:.1%} ± {r['stderr']:.1%}（{r['games']:,} 局、決着なし {r['unfinished']}）", flush=True)
    if x.out:
        x.out.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
