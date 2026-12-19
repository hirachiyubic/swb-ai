"""SV AiRENA の公開ランキング（GET /api/leaderboard）から、相手役のデッキ一覧 data/opponent_decks.json を作る。

    python -B stage2/make_opponent_decks.py [--per-class 3] [--top 300]

レート上位 --top 体のデッキを、クラスごとにレートの高い順で重複なく --per-class 個まで選ぶ。
swb-core のカード表（data/cards.json）に無いカードを含むデッキは飛ばす。
"""
from __future__ import annotations

import argparse
import collections
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API = "https://api.sv-ai-arena.dev/api/leaderboard"


def fetch(top: int) -> list[dict]:
    items, page = [], 1
    while len(items) < top:
        req = urllib.request.Request(f"{API}?page={page}&pageSize=100", headers={"User-Agent": "swbai-deckpool"})
        with urllib.request.urlopen(req, timeout=30) as r:
            d = json.load(r)
        items += d["items"]
        if page >= d["totalPages"]:
            break
        page += 1
    return items[:top]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=3)
    ap.add_argument("--top", type=int, default=300)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "opponent_decks.json")
    args = ap.parse_args()
    cards = json.loads((ROOT / "data" / "cards.json").read_text(encoding="utf-8"))["cards"]
    picked: dict[int, list[dict]] = collections.defaultdict(list)
    seen = set()
    skipped = 0
    for it in fetch(args.top):
        ids = sorted(int(c) for c in it["deckCardIds"])
        if len(ids) != 40 or tuple(ids) in seen:
            continue
        if any(str(c) not in cards for c in ids):
            skipped += 1
            continue
        classes = collections.Counter(cards[str(c)][4] for c in ids if cards[str(c)][4] != 0)
        if len(classes) != 1:
            continue
        cls = next(iter(classes))
        if len(picked[cls]) >= args.per_class:
            continue
        seen.add(tuple(ids))
        picked[cls].append({"class_id": cls, "class_name": it["deckClass"], "agent": it["name"], "rating": it["rating"], "card_ids": ids})
    decks = [d for cls in sorted(picked) for d in picked[cls]]
    out = {"source": API, "fetched": time.strftime("%Y-%m-%d"), "decks": decks}
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(decks)} decks -> {args.out}（swb-core に無いカードで除外 {skipped}）")
    for d in decks:
        print(f"  class {d['class_id']} {d['class_name']} {d['agent']} {d['rating']}")


if __name__ == "__main__":
    main()
