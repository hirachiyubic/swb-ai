"""swb-core のランダム対局から「どのカードのどの行動で、最初の選択が何を指すか」を集め、
SV AiRENA 用の選択ヒント表 data/choice_hints.json を作る。

    python -B selfplay/make_choice_hints.py --core /path/to/swb-core [--games 400]

SV AiRENA は効果の選択候補を番号でしか返さないので、C# 側はこの表を見て
「相手フォロワー」「自分の手札」などの候補を自前で組み立てる。
対象が1種類に決まらない（自分と相手の両方を含むなど）カードは表に入れない。
キーは "<行動>:<cardId>"、行動は play / enhance / accelerate / crystallize / evolve / super_evolve / activate。
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

import swb_core as sc

NEMESIS_DECK = {
    10503210: 3, 10573310: 3, 10574120: 3, 10874110: 2, 10874120: 3,
    10974120: 2, 11002110: 1, 11003210: 3, 11071110: 3, 11072110: 3,
    11072310: 2, 11073110: 3, 11073310: 3, 11074110: 3, 11074120: 3,
}
KINDS = {("hand", "self"): "own_hand", ("board", "opponent"): "opp_board", ("board", "self"): "own_board"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=Path, required=True)
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "data" / "choice_hints.json")
    args = ap.parse_args()
    sc.load_bundle(str(args.core / "data" / "bundle.json"))
    ids = [c for c, n in sorted(NEMESIS_DECK.items()) for _ in range(n)]
    rng = random.Random(2)
    seen: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for s in range(args.games):
        g = sc.Game(ids, 7, ids, 7, s)
        g.reset(s)
        pending = None
        while True:
            acts = g.legal_actions()
            descs = [json.loads(sc.describe_action(g, a)) for a in acts]
            if pending and all(d["type"] == "choose" for d in descs):
                for d in descs:  # 候補全体の種類を数える（混在なら複数種類になる）
                    t = d["option"].get("target") or {}
                    seen[pending][(t.get("zone"), t.get("owner"))] += 1
                pending = None
            k = rng.randrange(len(acts))
            d = descs[k]
            if d["type"] in ("play", "play_special", "evolve", "super_evolve", "activate"):
                kind = d.get("mode_type") if d["type"] == "play_special" else d["type"]
                pending = f"{kind}:{d['card']}"
            elif d["type"] != "choose":
                pending = None
            _, term, trunc = g.step(acts[k])
            if term or trunc:
                break
    hints = {}
    for key, counter in sorted(seen.items()):
        if len(counter) == 1 and next(iter(counter)) in KINDS:
            hints[key] = KINDS[next(iter(counter))]
    args.out.write_text(json.dumps({"source": "swb-core random self-play", "hints": hints}, indent=1) + "\n", encoding="utf-8")
    skipped = sorted(set(seen) - set(hints))
    print(f"{len(hints)} hints -> {args.out}; mixed/unknown: {skipped}")


if __name__ == "__main__":
    main()
