"""第11弾のデッキで、ルールBot（stage10）と探索Bot（C# と同じ swb_ffi）を同じ対局に座らせて勝率を比べる。

    python -B selfplay/season11/duel11.py --decks decks11.json --mine royal_snow \
        --a rule --a search:4/16:allclass.onnx:0.5 --foe search:4/16:allclass.onnx:0.5 --games 46 [--save out_dir]

Bot の書き方は `rule`（デッキに stage10 の方針があればそれ、なければ標準）か `search:世界数/ビーム幅[,設定=値]:モデル:α`（モデルなしは `-`）。
decks11.json は {"名前": {"cards": [40枚], "class_id": n}}。mine 以外の全デッキを相手に、先後を入れ替えて順に当てる。
swb_core（Python）と swb_ffi に同じ種の対局を持たせ、同じ手で同時に進める。--save で各手番の初めの観測と勝敗を残す（価値の学習用）。
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "selfplay"), str(ROOT / "stage10")]
BUNDLE = str(ROOT / "data" / "swb_bundle.json")


def start():
    global D, P, R, LIB, BOOK, MODELS, PLANS
    os.environ["RAYON_NUM_THREADS"] = "1"
    import plans as P
    import rulebot as R
    import search_duel as D
    R.sc.load_bundle(BUNDLE)
    BOOK, LIB, MODELS, PLANS = R.CardBook(BUNDLE), D.load_lib(None), {}, P.load()


def make(spec, seed, name, foe_class, foe_cards):
    if spec == "rule":
        bot = R.RuleBot(BOOK, PLANS[name]["plan"] if name in PLANS else P.Plan())
        return lambda game, env: bot.act(game), lambda: None
    _, cfg, model, alpha = spec.split(":")
    if model != "-" and model not in MODELS:
        MODELS[model] = D.Model(model, 1)
    bot = D.Bot(LIB, cfg, seed, MODELS.get(model), float(alpha), foe_class, foe_cards)
    return lambda game, env: bot.act(env), bot.close


def match(job):
    spec, foe_spec, mine, foe, decks, seed, first = job
    sides = [(spec, mine), (foe_spec, foe)]
    pair = [(sorted(decks[n]["cards"]), decks[n]["class_id"]) for _, n in sides]
    game = R.sc.new_game(*pair[0], *pair[1], seed, first)
    env = LIB.swb_game_new(D.ids(pair[0][0]), pair[0][1], D.ids(pair[1][0]), pair[1][1], seed, first)
    bots = [make(s, seed * 2 + i + 1, n, pair[1 - i][1], pair[1 - i][0]) for i, (s, n) in enumerate(sides)]
    obs, seats, seen = [], [], set()
    for _ in range(2000):
        if game.terminated or game.truncated:
            break
        seat = game.decision_player
        if game.turn not in seen:
            seen.add(game.turn)
            obs.append(np.frombuffer(game.observation_v4(), np.uint8))
            seats.append(seat)
        a = bots[seat][0](game, env)
        game.step(a)
        if LIB.swb_env_step(env, a) != 0:
            raise RuntimeError(D.last_error(LIB))
    winner = game.winner if game.terminated else None
    LIB.swb_env_free(env)
    for b in bots:
        b[1]()
    return spec, foe, first, winner, game.turn, np.stack(obs), np.array(seats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decks", required=True)
    ap.add_argument("--mine", required=True)
    ap.add_argument("--a", action="append", required=True)
    ap.add_argument("--foe", required=True)
    ap.add_argument("--only", default="", help="相手デッキの名前（カンマ区切り）。省略で全部")
    ap.add_argument("--games", type=int, default=46)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--save")
    x = ap.parse_args()
    decks = json.loads(Path(x.decks).read_text(encoding="utf-8"))
    foes = [n for n in decks if n != x.mine and (not x.only or n in x.only.split(","))]
    jobs = [(a, x.foe, x.mine, foes[g // 2 % len(foes)], decks, x.seed + g // 2, g % 2) for g in range(x.games) for a in x.a]
    rows, keep = defaultdict(list), []
    t0 = time.time()
    with ProcessPoolExecutor(x.workers, initializer=start) as pool:
        for spec, foe, first, winner, turn, obs, seats in pool.map(match, jobs):
            rows[spec].append((foe, first, winner == 0))
            if winner is not None:
                keep.append((obs, np.where(seats == winner, 1, -1)))
    for spec, r in rows.items():
        w = [k[2] for k in r]
        print(f"{x.mine} {spec}: {sum(w)}/{len(w)} = {np.mean(w):.0%}  先攻 {np.mean([k[2] for k in r if k[1] == 0]):.0%} 後攻 {np.mean([k[2] for k in r if k[1] == 1]):.0%}")
        lost = defaultdict(int)
        for foe, _, won in r:
            lost[foe] += not won
        print("   負け:", {k: v for k, v in sorted(lost.items(), key=lambda t: -t[1]) if v})
    print(f"{time.time() - t0:.0f}秒")
    if x.save:
        Path(x.save).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(x.save) / f"{x.mine}_{x.seed}.npz", obs=np.concatenate([k[0] for k in keep]), win=np.concatenate([k[1] for k in keep]),
                            game=np.concatenate([np.full(len(k[1]), i) for i, k in enumerate(keep)]))


if __name__ == "__main__":
    main()
