"""SV AiRENA のランクマで自分のエージェントが実際に当たった相手のデッキを集め、段階3の 21 デッキと合わせて
学習用のデッキ一覧 data/train_decks.json を作る。キーは要らない（公開 API だけ使う）。

    python -B stage5/make_ranked_decks.py [--agents swbai] [--out data/train_decks.json]

--agents は名前の頭（カンマ区切りで複数可）か agentId。ランキングから当てはまるエージェントを探し、
GET /api/agents/{id}/games の全ページから相手を集め、相手のデッキをランキング（無ければ相手の対局一覧の agent 欄）から引く。
同じ 40 枚は 1 つにまとめ、当たった回数を "seen" に入れる。swb-core のカード表（data/cards.json）に無いカードを含むデッキと、
2 クラスにまたがるデッキは飛ばす。
"""
from __future__ import annotations

import argparse
import collections
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API = "https://api.sv-ai-arena.dev/api"


def get(path: str):
    for k in range(4):
        try:
            req = urllib.request.Request(API + path, headers={"User-Agent": "swbai-deckpool"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except Exception:
            if k == 3:
                raise
            time.sleep(2 * (k + 1))


def leaderboard() -> list[dict]:
    items, page = [], 1
    while True:
        d = get(f"/leaderboard?page={page}&pageSize=100")
        items += d["items"]
        if page >= d["totalPages"]:
            return items
        page += 1


def games_of(agent_id: str) -> tuple[dict, list[dict]]:
    out, page = [], 1
    while True:
        d = get(f"/agents/{agent_id}/games?page={page}&pageSize=50")
        out += d["games"]
        if page >= d["totalPages"]:
            return d["agent"], out
        page += 1
        time.sleep(0.3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", default="swbai", help="自分のエージェントの名前の頭か agentId（カンマ区切り）")
    ap.add_argument("--base", type=Path, default=ROOT / "data" / "opponent_decks.json", help="一緒に入れるデッキ（段階3の 21 デッキ）")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "train_decks.json")
    ap.add_argument("--cards", type=Path, default=ROOT / "data" / "cards.json")
    ap.add_argument("--rated-only", type=int, default=1, help="1 = レート戦だけ数える")
    ap.add_argument("--leaderboard-top", type=int, default=0,
                    help="ランキング上位この数のエージェントのデッキも入れる（当たっていない相手のカードも学習で見るように。0 = 入れない）")
    args = ap.parse_args()
    cards = json.loads(args.cards.read_text(encoding="utf-8"))["cards"]
    board = leaderboard()
    by_id = {x["agentId"]: x for x in board}
    keys = [k.strip() for k in args.agents.split(",") if k.strip()]
    mine = [x for x in board if any(x["agentId"] == k or x["name"].lower().startswith(k.lower()) for k in keys)]
    mine_ids = {x["agentId"] for x in mine} | {k for k in keys if len(k) == 36}
    if not mine_ids:
        raise SystemExit(f"--agents {args.agents} に当たるエージェントがランキングにありません")

    seen = collections.Counter()
    opp_games = 0
    for aid in sorted(mine_ids):
        agent, games = games_of(aid)
        print(f"{agent['name']}（{agent['deckClass']}）: 対局 {len(games)}", flush=True)
        for g in games:
            if g.get("status") != "finished" or (args.rated_only and not g.get("isRated")):
                continue
            opp = g["secondAgentId"] if g["firstAgentId"] == aid else g["firstAgentId"]
            if opp in mine_ids:
                continue
            seen[opp] += 1
            opp_games += 1

    decks: dict[tuple, dict] = {}
    skipped = collections.Counter()
    for opp, n in seen.most_common():
        info = by_id.get(opp)
        if info is None:
            info, _ = get(f"/agents/{opp}/games?page=1&pageSize=1")["agent"], None
            time.sleep(0.3)
        ids = sorted(int(c) for c in info.get("deckCardIds") or [])
        if len(ids) != 40:
            skipped["40 枚でない"] += n
            continue
        if any(str(c) not in cards for c in ids):
            skipped["swb-core に無いカード"] += n
            continue
        classes = collections.Counter(cards[str(c)][4] for c in ids if cards[str(c)][4] != 0)
        if len(classes) != 1:
            skipped["2 クラス"] += n
            continue
        key = tuple(ids)
        if key in decks:
            decks[key]["seen"] += n
            continue
        decks[key] = {"class_id": next(iter(classes)), "class_name": info["deckClass"], "agent": info["name"],
                      "rating": info.get("rating", 0), "card_ids": ids, "seen": n, "from": "ranked"}

    if args.leaderboard_top:  # 当たっていない相手も、ランキング上位のデッキはすべて入れる（seen は 0）
        for info in sorted(board, key=lambda x: -x.get("rating", 0))[:args.leaderboard_top]:
            ids = sorted(int(c) for c in info.get("deckCardIds") or [])
            if len(ids) != 40 or any(str(c) not in cards for c in ids):
                skipped["ランキング: 40 枚でないか swb-core に無いカード"] += 1
                continue
            classes = collections.Counter(cards[str(c)][4] for c in ids if cards[str(c)][4] != 0)
            if len(classes) != 1 or tuple(ids) in decks:
                continue
            decks[tuple(ids)] = {"class_id": next(iter(classes)), "class_name": info["deckClass"], "agent": info["name"],
                                 "rating": info.get("rating", 0), "card_ids": ids, "seen": 0, "from": "leaderboard"}

    base = json.loads(args.base.read_text(encoding="utf-8"))["decks"]
    merged = [dict(d, **{"from": d.get("from", "top21")}) for d in base]
    base_keys = {tuple(sorted(d["card_ids"])) for d in base}
    for key, d in decks.items():
        if key in base_keys:
            for m in merged:
                if tuple(sorted(m["card_ids"])) == key:
                    m["seen"] = m.get("seen", 0) + d["seen"]
            continue
        merged.append(d)
    out = {"source": f"{args.base.name} + {API}/agents/{{id}}/games（{', '.join(x['name'] for x in mine) or args.agents}）",
           "fetched": time.strftime("%Y-%m-%d"), "decks": merged}
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    added = len(merged) - len(base)
    print(f"ランクマの相手 {len(seen)} 体（{opp_games} 局）→ 新しいデッキ {added} 個。合計 {len(merged)} デッキ -> {args.out}")
    if skipped:
        print("飛ばした局:", dict(skipped))
    per = collections.Counter(d["class_name"] for d in merged)
    print("クラスごと:", dict(per))
    print(f"カードの種類: {len({c for d in merged for c in d['card_ids']})}")


if __name__ == "__main__":
    main()
