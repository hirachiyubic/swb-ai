"""段階11の学習に使うデッキ一覧を作る。

    python -B make_decks.py --bundle bundle11.json --old train_decks_all.json --out set11_decks.json --old-out old_decks.json

--out は学習の両方の席に配る一覧。7 クラスとも同じ数（--per-class）にそろえ、中身は次の 3 種類。
  new      第11弾の14デッキそのもの（多めに当たるよう重ねて入れる）
  variant  14デッキの数枚を、同じクラスか中立の別のカードに替えたもの。決まった40枚だけを覚えないようにする
  old      第10弾までのランキングのデッキのうち、第11弾の環境（基本カードと第6〜11弾）でも使えるもの
  ranked   ランキングで実際に使われている第11弾のデッキ（--ranked を渡したときだけ。段階13）
--old-out は old だけの一覧。いまのモデルが知っている打ち方を忘れないための対局に使う。
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "stage10"):
    if (p / "plans.py").exists():
        sys.path.insert(0, str(p))
        break
import plans  # noqa: E402

SETS = {100, 106, 107, 108, 109, 110, 111}  # 第11弾の環境で使えるカードセット
CLASS_NAMES = {1: "エルフ", 2: "ロイヤル", 3: "ウィッチ", 4: "ドラゴン", 5: "ナイトメア", 6: "ビショップ", 7: "ネメシス"}


def legal(cards):
    return len(cards) == 40 and all(c // 100000 in SETS for c in cards)


def old_decks(path, top=0, check=True):
    """第11弾の環境でも使える、いままでのデッキ。{クラス: [デッキ, ...]}（レート順）"""
    out = defaultdict(list)
    for d in sorted(json.loads(Path(path).read_text(encoding="utf-8"))["decks"], key=lambda d: -d.get("rating", 0)):
        if (legal(d["card_ids"]) or not check) and not (top and len(out[d["class_id"]]) >= top):
            out[d["class_id"]].append(d)
    return out


def pool(bundle):
    """クラスごとの、入れ替えに使えるカード。{クラス: {番号: コスト}}（中立を含む）"""
    cards = [(int(c["card_id"]), int(c["class_id"]), int(c["cost"])) for c in json.loads(Path(bundle).read_text(encoding="utf-8"))["cards"]
             if c["is_collectible"] and int(c["card_id"]) // 100000 in SETS]
    return {k: {i: cost for i, cls, cost in cards if cls in (0, k)} for k in CLASS_NAMES}


def variant(cards, choices, rng, most=8):
    """2〜most 枚を、コストの近い別のカードに替える。"""
    deck = list(cards)
    for _ in range(rng.randint(2, most)):
        i = rng.randrange(40)
        near = [c for c, cost in choices.items() if abs(cost - choices[deck[i]]) <= 1 and c != deck[i] and deck.count(c) < 3]
        if near:
            deck[i] = rng.choice(near)
    assert max(Counter(deck).values()) <= 3
    return deck


def entry(cards, cls, agent, kind, plan=""):
    return {"card_ids": sorted(cards), "class_id": cls, "class_name": CLASS_NAMES[cls], "agent": agent, "rating": 0, "kind": kind, "plan": plan}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--old", type=Path, default=HERE.parent / "data" / "train_decks_all.json")
    ap.add_argument("--per-class", type=int, default=40)
    ap.add_argument("--repeat", type=int, default=6, help="14デッキそのものを重ねる数")
    ap.add_argument("--old-top", type=int, default=10, help="クラスごとに混ぜる、いままでのデッキの数の上限")
    ap.add_argument("--ranked", type=Path, help="第11弾のランキングのデッキの一覧。クラスごとに --ranked-share の割合を、このデッキで埋める")
    ap.add_argument("--ranked-share", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--old-out", type=Path, required=True)
    x = ap.parse_args()
    rng, choices, old = random.Random(x.seed), pool(x.bundle), old_decks(x.old, x.old_top)
    ranked = old_decks(x.ranked, check=False) if x.ranked else {}  # 実際に使われているので、カードセットは調べない（第1弾の《10131320》も使えている）
    out = []
    for cls in CLASS_NAMES:
        new = [(k, d) for k, d in plans.load().items() if d["class_id"] == cls]
        rows = [entry(d["cards"], cls, k, "new", k) for k, d in new for _ in range(x.repeat)]
        rows += [entry(d["card_ids"], cls, d["agent"], "old") for d in old[cls]]
        for i in range(round(x.per_class * x.ranked_share) if ranked.get(cls) else 0):  # デッキが少ないクラスでは同じものを重ねる
            d = ranked[cls][i % len(ranked[cls])]
            rows.append(entry(d["card_ids"], cls, d["agent"], "ranked"))
        while len(rows) < x.per_class:
            k, d = new[len(rows) % 2]
            rows.append(entry(variant(d["cards"], choices[cls], rng), cls, f"{k}+{len(rows)}", "variant", k))
        n = Counter(r["kind"] for r in rows)
        print(f"{CLASS_NAMES[cls]}: 第11弾 {n['new']}・入れ替え {n['variant']}・いままで {n['old']}" + (f"・ランキング {n['ranked']}（{len(ranked.get(cls, []))} 種）" if ranked else ""))
        out += rows
    x.out.write_text(json.dumps({"source": "stage11/make_decks.py", "decks": out}, ensure_ascii=False), encoding="utf-8")
    x.old_out.write_text(json.dumps({"source": "stage11/make_decks.py", "decks": [r for r in out if r["kind"] == "old"]}, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
