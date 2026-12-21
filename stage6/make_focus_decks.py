"""相手デッキを「レート上位の特定クラス」に寄せた学習用デッキ一覧を作る（苦手クラスの追加学習用）。

    python -B stage6/make_focus_decks.py --decks data/train_decks_all.json --classes 5,6 --top 15 --share 0.6 \
        --out data/train_decks_focus.json

- 寄せるクラス（既定 5 ナイトメア・6 ビショップ）は、レート上位 --top 個のデッキだけ残す（自分のデッキ --my-deck は必ず残す）。
  --leaderboard を付けると、SV AiRENA のいまのランキングから、そのクラスの上位デッキを足してから選ぶ（レートも最新に直す）。
- 残りのクラスはそのまま残す（寄せすぎて他のクラスへの強さを忘れないように）。
- 学習の相手の引き方が uniform のとき、寄せるクラスが全体の --share になるクラスの重みを計算し、
  train_ppo.py の --class-boost に渡す文字列を出力の "class_boost" と標準出力に書く。
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLASS_NAMES = {1: "エルフ", 2: "ロイヤル", 3: "ウィッチ", 4: "ドラゴン", 5: "ナイトメア", 6: "ビショップ", 7: "ネメシス"}


def from_leaderboard(classes: set[int], cards: dict) -> list[dict]:
    sys.path.insert(0, str(ROOT / "stage5"))
    from make_ranked_decks import leaderboard  # noqa: E402
    out = []
    for info in leaderboard():
        ids = sorted(int(c) for c in info.get("deckCardIds") or [])
        if len(ids) != 40 or any(str(c) not in cards for c in ids):
            continue
        cls = collections.Counter(cards[str(c)][4] for c in ids if cards[str(c)][4] != 0)
        if len(cls) != 1 or next(iter(cls)) not in classes:
            continue
        out.append({"class_id": next(iter(cls)), "class_name": info["deckClass"], "agent": info["name"],
                    "rating": info.get("rating", 0), "card_ids": ids, "seen": 0, "from": "leaderboard"})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decks", type=Path, default=ROOT / "data" / "train_decks_all.json")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "train_decks_focus.json")
    ap.add_argument("--classes", default="5,6", help="寄せるクラス（5 ナイトメア・6 ビショップ）")
    ap.add_argument("--top", type=int, default=15, help="寄せるクラスごとに残すレート上位のデッキ数")
    ap.add_argument("--share", type=float, default=0.6, help="寄せるクラスが相手全体に占める割合（uniform で引くとき）")
    ap.add_argument("--my-deck", default="Nightmare-Champ")
    ap.add_argument("--leaderboard", action="store_true", help="いまのランキングから寄せるクラスの上位デッキを足す")
    ap.add_argument("--cards", type=Path, default=ROOT / "data" / "cards.json")
    ap.add_argument("--eval-out", type=Path, help="寄せたクラスの上位デッキ＋自分のデッキだけの一覧（評価用）も書く")
    args = ap.parse_args()
    classes = {int(x) for x in args.classes.split(",") if x.strip()}
    src = json.loads(args.decks.read_text(encoding="utf-8"))
    decks = list(src["decks"])

    if args.leaderboard:
        cards = json.loads(args.cards.read_text(encoding="utf-8"))["cards"]
        fresh = from_leaderboard(classes, cards)
        by_key = {tuple(sorted(d["card_ids"])): d for d in decks}
        for d in fresh:
            k = tuple(d["card_ids"])
            if k in by_key:
                by_key[k]["rating"] = max(by_key[k].get("rating", 0), d["rating"])
            else:
                decks.append(d)
                by_key[k] = d
        print(f"ランキングから寄せるクラスのデッキ {len(fresh)} 個を確認", flush=True)

    keep, focus = [], collections.defaultdict(list)
    for d in decks:
        if int(d["class_id"]) in classes and d.get("agent") != args.my_deck:
            focus[int(d["class_id"])].append(d)
        else:
            keep.append(d)
    chosen = []
    for c in sorted(classes):
        top = sorted(focus[c], key=lambda d: -d.get("rating", 0))[:args.top]
        for d in top:
            d["focus"] = True
        chosen += top
        rs = [d.get("rating", 0) for d in top]
        print(f"{CLASS_NAMES.get(c, c)}: {len(focus[c])} 個から上位 {len(top)} 個（レート {max(rs) if rs else '-'}〜{min(rs) if rs else '-'}）", flush=True)
    merged = keep + chosen

    n_focus = len(chosen)
    n_other = len(merged) - n_focus
    if not 0 < args.share < 1 or n_focus == 0:
        raise SystemExit("--share は 0 と 1 の間、寄せるクラスのデッキが 1 個以上必要です")
    boost = args.share * n_other / ((1 - args.share) * n_focus)
    # 自分のデッキ（寄せるクラスでも keep に入れた）にも倍率が掛かるが、相手として引かれるのは 1 個分なので無視できる
    boost_s = ",".join(f"{c}:{boost:.2f}" for c in sorted(classes))
    share = collections.Counter()
    for d in merged:
        share[int(d["class_id"])] += boost if int(d["class_id"]) in classes else 1.0
    tot = sum(share.values())
    out = {"source": f"{args.decks.name} を {','.join(CLASS_NAMES.get(c, str(c)) for c in sorted(classes))} の上位 {args.top} 個に寄せたもの",
           "fetched": time.strftime("%Y-%m-%d"), "class_boost": boost_s, "decks": merged}
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"合計 {len(merged)} デッキ -> {args.out}", flush=True)
    if args.eval_out:
        mine = [d for d in merged if d.get("agent") == args.my_deck]
        ev = {"source": "寄せたクラスの上位デッキ（評価用）", "fetched": out["fetched"], "decks": chosen + mine}
        args.eval_out.write_text(json.dumps(ev, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"評価用 {len(chosen)} デッキ＋自分のデッキ -> {args.eval_out}", flush=True)
    print("相手のクラスの割合: " + "、".join(f"{CLASS_NAMES.get(c, c)} {v / tot:.0%}" for c, v in share.most_common()), flush=True)
    print(f"CLASS_BOOST={boost_s}", flush=True)


if __name__ == "__main__":
    main()
