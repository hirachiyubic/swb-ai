"""14デッキの総当たり。先攻・後攻を入れ替えて同じ数ずつ戦い、勝率の表を書き出す。

使い方: python round_robin.py --bundle bundle11.json --games 20 --out results.json
--games は1組あたりの試合数（半分ずつ先攻）。
"""
import argparse
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import plans
import rulebot

BOOK = None


def start(path):
    global BOOK
    rulebot.sc.load_bundle(path)
    BOOK = rulebot.CardBook(path)


def match(job):
    a, b, seed, first = job
    decks = plans.load()
    bots = [rulebot.RuleBot(BOOK, decks[x]["plan"]) for x in (a, b)]
    pair = [(decks[x]["cards"], decks[x]["class_id"]) for x in (a, b)]
    used = set()

    def note(game, seat, action):
        cid, how, _ = bots[seat].last or (None, None, None)
        if how == "play":
            used.add(cid)

    winner, turn = rulebot.play_game(bots, pair, seed, first, on_step=note)
    return a, b, first, winner, turn, sorted(used)


def jobs(names, games, seed, mirror=False):
    out = []
    for i, a in enumerate(names):
        for b in names[i if mirror else i + 1:]:
            for g in range(games):
                out.append((a, b, seed + 7919 * len(out), g % 2))
    return out


def run(bundle, names, games, seed=1, workers=None):
    todo = jobs(names, games, seed)
    with ProcessPoolExecutor(workers or os.cpu_count(), initializer=start, initargs=(bundle,)) as pool:
        yield from pool.map(match, todo, chunksize=4)


def table(rows, names):
    win, played, first = defaultdict(float), defaultdict(int), [0, 0]
    turns = 0
    for a, b, f, w, t, _ in rows:
        turns += t
        for x, y, seat in ((a, b, 0), (b, a, 1)):
            played[x, y] += 1
            win[x, y] += 0.5 if w is None else float(w == seat)
        if w is not None:
            first[0] += w == f
            first[1] += 1
    total = {x: sum(win[x, y] for y in names) / max(sum(played[x, y] for y in names), 1) for x in names}
    return {
        "win_rate": total,
        "matchups": {x: {y: win[x, y] / played[x, y] for y in names if played[x, y]} for x in names},
        "first_player_win_rate": first[0] / max(first[1], 1),
        "unfinished": sum(r[3] is None for r in rows),
        "average_turns": turns / max(len(rows), 1) / 2,
        "games": len(rows),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", required=True)
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--decks", nargs="*", help="名前を絞るとき")
    p.add_argument("--out", default="results.json")
    p.add_argument("--workers", type=int)
    args = p.parse_args()
    decks = plans.load()
    names = args.decks or list(decks)
    began = time.time()
    rows = list(run(args.bundle, names, args.games, args.seed, args.workers))
    r = table(rows, names)
    r["cards_used"] = sorted({c for x in rows for c in x[5]})
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(r, fh, ensure_ascii=False, indent=1)
    for x in sorted(names, key=lambda x: -r["win_rate"][x]):
        print(f"{r['win_rate'][x]:6.1%}  {decks[x]['title']}")
    print(f"{r['games']}試合 / 先攻勝率 {r['first_player_win_rate']:.1%} / 平均{r['average_turns']:.1f}ターン / "
          f"決着なし {r['unfinished']} / {time.time() - began:.0f}秒")


if __name__ == "__main__":
    main()
