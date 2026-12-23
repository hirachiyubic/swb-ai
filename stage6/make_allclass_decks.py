"""全クラスを使う学習用に、デッキ一覧を「自分の席」「相手の席」「評価」の 3 つに分ける。

    python -B stage6/make_allclass_decks.py --decks data/train_decks_all.json --my-top 3 --opp-top 20 \
        --out train_decks_allclass.json --my-out my_decks_allclass.json --eval-me-out eval_me_allclass.json

- 自分の席（--my-out）: 7 クラスそれぞれ、レート上位 --my-top 個。train_ppo.py の --my-decks に渡すと、1 局ごとにクラス均等で引く。
- 相手の席（--out）: 7 クラスそれぞれ、レート上位 --opp-top 個（0 = 全部）。クラスごとのデッキ数の違いを打ち消して、
  uniform で引いたときに 7 クラスが同じ割合で当たるクラスの重みを "class_boost" と標準出力に書く（train_ppo.py の --class-boost に渡す）。
  --boost '5:1.5' のように書くと、その上にクラスの倍率を掛ける。
- 評価（--eval-me-out）: 7 クラスそれぞれのレート 1 位のデッキ。最後の評価で、クラスごとにこのデッキを持たせて強さを測る。
"""
from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLASS_NAMES = {1: "エルフ", 2: "ロイヤル", 3: "ウィッチ", 4: "ドラゴン", 5: "ナイトメア", 6: "ビショップ", 7: "ネメシス"}


def parse_boost(spec: str) -> dict[int, float]:
    out = {}
    for part in filter(None, (x.strip() for x in spec.split(","))):
        k, v = part.split(":")
        out[int(k)] = float(v)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decks", type=Path, default=ROOT / "data" / "train_decks_all.json")
    ap.add_argument("--my-top", type=int, default=3, help="自分の席に使う、クラスごとのレート上位のデッキ数")
    ap.add_argument("--opp-top", type=int, default=20, help="相手の席に使う、クラスごとのレート上位のデッキ数（0 = 全部）")
    ap.add_argument("--boost", default="", help="相手のクラスの倍率（均等にしたあとに掛ける）。例 '5:1.5'")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--my-out", type=Path, required=True)
    ap.add_argument("--eval-me-out", type=Path, required=True)
    args = ap.parse_args()

    src = json.loads(args.decks.read_text(encoding="utf-8"))
    by = collections.defaultdict(list)
    for d in src["decks"]:
        if len(d["card_ids"]) == 40:
            by[int(d["class_id"])].append(d)
    if len(by) < 7:
        print(f"※ クラスが {len(by)} つしかありません: {sorted(CLASS_NAMES.get(c, c) for c in by)}", flush=True)

    mine, opp, ev = [], [], []
    for c in sorted(by):
        ds = sorted(by[c], key=lambda d: -d.get("rating", 0))
        m = ds[:args.my_top]
        o = ds[:args.opp_top] if args.opp_top > 0 else ds
        mine += m
        opp += o
        ev.append(ds[0])
        print(f"{CLASS_NAMES.get(c, c)}: {len(ds)} 個｜自分 {', '.join(f'{d['agent']}({d.get('rating', 0)})' for d in m)}｜"
              f"相手 {len(o)} 個（レート {o[0].get('rating', 0)}〜{o[-1].get('rating', 0)}）", flush=True)

    n = collections.Counter(int(d["class_id"]) for d in opp)
    mean = sum(n.values()) / len(n)
    extra = parse_boost(args.boost)
    mult = {c: mean / k * extra.get(c, 1.0) for c, k in n.items()}
    boost_s = ",".join(f"{c}:{mult[c]:.3f}" for c in sorted(mult))
    share = {c: n[c] * mult[c] for c in n}
    tot = sum(share.values())

    today = time.strftime("%Y-%m-%d")
    base = args.decks.name
    args.out.write_text(json.dumps({"source": f"{base} の各クラス上位 {args.opp_top or '全部'}（相手の席）", "fetched": today,
                                    "class_boost": boost_s, "decks": opp}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    args.my_out.write_text(json.dumps({"source": f"{base} の各クラス上位 {args.my_top}（自分の席）", "fetched": today, "decks": mine},
                                      ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    args.eval_me_out.write_text(json.dumps({"source": f"{base} の各クラス 1 位（評価で自分に持たせる）", "fetched": today, "decks": ev},
                                           ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"自分の席 {len(mine)} デッキ -> {args.my_out}｜相手の席 {len(opp)} デッキ -> {args.out}｜評価 {len(ev)} デッキ -> {args.eval_me_out}", flush=True)
    print("相手のクラスの割合: " + "、".join(f"{CLASS_NAMES.get(c, c)} {v / tot:.0%}" for c, v in sorted(share.items(), key=lambda x: -x[1])), flush=True)
    print(f"CLASS_BOOST={boost_s}", flush=True)


if __name__ == "__main__":
    main()
