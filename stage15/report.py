"""いまの学習の様子を 1 画面にまとめる： python3 -B report.py --root <学習のフォルダ>"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True)
x = ap.parse_args()
CLASS = ("エルフ", "ロイヤル", "ウィッチ", "ドラゴン", "ナイトメア", "ビショップ", "ネメシス")
rows = []
for f in sorted((x.root / "work").glob("w*/status.json")):
    try:
        rows.append(json.loads(f.read_text()))
    except ValueError:
        pass  # 書き途中
live = [r for r in rows if time.time() - r["time"] < 600]
print(f"動いている台数 {len(live)} / {len(rows)}・合計 {sum(r['speed'] for r in live):,.0f} 局/秒・通算 {max([r['total'] for r in rows], default=0) / 1e6:.2f}M 局")
if rows:
    t = sum(np.array(r["tally"]) for r in rows)  # [相手][先攻・後攻][クラス][勝ち・局数]。各台が最後に始めてからの合計
    for k, name in enumerate(("今の自分どうし", "過去の自分に", "上位をまねた相手に")):
        w, n = t[k, ..., 0], t[k, ..., 1]
        if not n.sum():
            continue
        print(f"{name}：先攻 {w[0].sum() / max(1, n[0].sum()):.1%}（{n[0].sum():,.0f} 局）・後攻 {w[1].sum() / max(1, n[1].sum()):.1%}（{n[1].sum():,.0f} 局）")
        print("　" + "・".join(f"{c} {w[0, i] / max(1, n[0, i]):.0%}/{w[1, i] / max(1, n[1, i]):.0%}（{n[:, i].sum() / n.sum():.0%}）" for i, c in enumerate(CLASS, 1)))
    print("　クラスの数字は、先攻の勝率/後攻の勝率（そのクラスを使った割合）")
f = x.root / "eval.txt"
if f.exists():
    print("\n強さの測定（先読みなし）\n" + f.read_text().strip())
