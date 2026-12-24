"""段階14（1億局）のデッキ一覧を作る。

    python -B decks.py --bundle bundle.json --ranked ranked_decks_s11.json --old train_decks_all.json --out decks14.json

クラスごとに 40 枠。両方の席に同じ一覧から配る（クラス均等）。
  ranked   ランキングで使われている第11弾のデッキと、自分がランクマで使っている 2 つ（20 枠。種類が少ないクラスは重ねる）
  variant  ranked の 2〜6 枚を、同じクラスか中立の近いコストのカードに替えたもの（12 枠）
  new      自作の14デッキ（2 つずつ、4 枠）
  old      第11弾の環境でも使える、いままでのデッキ（4 枠まで。足りない分は variant）
held は学習に入れないデッキ（4 種以上あるクラスから 1 つずつ）。知らないデッキでの強さを測るためだけに、別のファイルに書く。
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "stage11"):
    if (p / "make_decks.py").exists():
        sys.path.insert(0, str(p))
        break
from make_decks import CLASS_NAMES, entry, old_decks, plans, pool, variant  # noqa: E402

# 自分のランクマのデッキ（csharp の Decks.cs の nightmare11-revive と royal-tina）
OWN = {
    "own-nightmare": (5, {10052110: 3, 10751120: 3, 10752110: 3, 10753310: 3, 10754110: 3, 10754120: 3, 10854110: 1, 10854120: 1, 10951120: 3,
                          10952110: 3, 10954110: 3, 10954120: 3, 11002110: 3, 11054110: 2, 11054120: 3}),
    "own-royal": (2, {10021110: 2, 10624110: 2, 10624120: 3, 10724110: 3, 10724120: 3, 10804110: 2, 10824110: 3, 10924120: 1, 11003210: 3,
                      11021110: 3, 11022110: 3, 11023110: 3, 11023310: 3, 11024110: 3, 11123110: 3}),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--ranked", type=Path, required=True)
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--held-out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=14)
    x = ap.parse_args()
    rng, choices, old, ranked = random.Random(x.seed), pool(x.bundle), old_decks(x.old, 4), old_decks(x.ranked, check=False)
    for name, (cls, cards) in OWN.items():
        ranked[cls].append({"card_ids": [c for c, n in cards.items() for _ in range(n)], "class_id": cls, "agent": name})
    cost = {int(c["card_id"]): int(c["cost"]) for c in json.loads(x.bundle.read_text(encoding="utf-8"))["cards"]}
    rows, held = [], []
    for cls in CLASS_NAMES:
        real = ranked[cls]
        if len(real) >= 4:
            held.append(real.pop(len(real) // 2))  # レートが真ん中のデッキを外す
        mine = [entry(real[i % len(real)]["card_ids"], cls, real[i % len(real)]["agent"], "ranked") for i in range(20)]
        mine += [entry(d["cards"], cls, k, "new", k) for k, d in plans.load().items() if d["class_id"] == cls for _ in range(2)]
        mine += [entry(d["card_ids"], cls, d["agent"], "old") for d in old[cls]]
        while len(mine) < 40:
            d = real[len(mine) % len(real)]
            cards = d["card_ids"]
            near = {**{c: cost[c] for c in cards}, **choices[cls]}  # 第11弾の環境の外のカード（ウィッチの《10131320》）が入っていても替えられるように
            mine.append(entry(variant(cards, near, rng, 6), cls, f"{d['agent']}+{len(mine)}", "variant"))
        n = Counter(r["kind"] for r in mine)
        print(f"{CLASS_NAMES[cls]}: ランキング {n['ranked']}（{len(real)} 種）・入れ替え {n['variant']}・自作 {n['new']}・いままで {n['old']}")
        rows += mine
    held = [entry(d["card_ids"], d["class_id"], d["agent"], "held") for d in held]
    for path, decks in ((x.out, rows), (x.held_out, held)):
        assert all(len(d["card_ids"]) == 40 for d in decks)
        path.write_text(json.dumps({"source": "stage14/decks.py", "decks": decks}, ensure_ascii=False), encoding="utf-8")
    print("学習に入れないデッキ:", "、".join(f"{d['class_name']} {d['agent']}" for d in held))


if __name__ == "__main__":
    main()
