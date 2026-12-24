"""第11弾のデッキで、ルールBot（stage10）と探索Bot（C# と同じ swb_ffi）を同じ対局に座らせて勝率を比べる。

    python -B selfplay/season11/duel11.py --decks decks11.json --mine royal_snow \
        --a rule --a search:4/16:allclass.onnx:0.5 --foe search:4/16:allclass.onnx:0.5 --games 46 [--save out_dir]

探索の設定の最後に `,pass=0.02` を付けると、終える手との差がそれ以内の札は出す。
`arena:Botフォルダ:世界数/ビーム幅:モデル:α:マリガン表` は、C# の Bot に AiRENA 形式の局面を渡す（実戦と同じ経路）。直接の探索と勝率が違えば、
局面の変換で何かが落ちている。
Bot の書き方は `rule`（デッキに stage10 の方針があればそれ、なければ標準）か `search:世界数/ビーム幅[,設定=値]:モデル:α`（モデルなしは `-`）。
decks11.json は {"名前": {"cards": [40枚], "class_id": n}}。mine 以外の全デッキを相手に、先後を入れ替えて順に当てる。
swb_core（Python）と swb_ffi に同じ種の対局を持たせ、同じ手で同時に進める。--save で各手番の初めの観測と勝敗を残す（価値の学習用）。
"""
import argparse
import ctypes as C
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
    global A, D, P, R, LIB, BOOK, MODELS, PLANS
    os.environ["RAYON_NUM_THREADS"] = "1"
    import arena_sim as A
    import plans as P
    import rulebot as R
    import search_duel as D
    R.sc.load_bundle(BUNDLE)
    BOOK, LIB, MODELS, PLANS = R.CardBook(BUNDLE), D.load_lib(None), {}, P.load()


def make(spec, seed, name, foe_class, foe_cards):
    if spec == "rule":
        bot = R.RuleBot(BOOK, PLANS[name]["plan"] if name in PLANS else P.Plan())
        return lambda game, env: bot.act(game), lambda: None
    if spec.startswith("arena:"):
        _, folder, cfg, model, alpha, mulligan = spec.split(":")
        worlds, beam = cfg.split("/")
        bot = A.ArenaProcessBot(f"dotnet {folder}/swbai.dll stdio --bot teacher --worlds {worlds} --beam {beam} --value-model {model} "
                                f"--value-alpha {alpha} --mulligan {mulligan} --search lethal_nodes=100000,lethal_worlds=2,lethal_ms=3000")

        def act(game, env):
            acts = game.legal_actions()
            return acts[bot.decide(game, game.decision_player, acts)]
        return act, bot.proc.kill
    _, cfg, model, alpha = spec.split(":")
    cfg, _, margin = cfg.partition(",pass=")
    if model != "-" and model not in MODELS:
        MODELS[model] = D.Model(model, 1)
    bot = D.Bot(LIB, cfg, seed, MODELS.get(model), float(alpha), foe_class, foe_cards)
    # `0.02/0.06/0.5` は、残り PP が 0〜3 / 4〜5 / 6以上 のときの幅（C# と同じ段）
    steps = [float(x) for x in margin.split("/")] if margin else []

    def width(game):
        pp = json.loads(R.sc.live_view(game, game.decision_player, 0))["me"]["pp"]
        return steps[min(len(steps) - 1, 2 if pp >= 6 else 1 if pp >= 4 else 0)]
    return (lambda game, env: no_pass(bot, env, width(game))) if margin else (lambda game, env: bot.act(env)), bot.close


def no_pass(bot, env, margin):
    """終える手を選んだとき、評価の差が margin 以内の札があればそれを出す（C# の ArenaTeacherBot と同じ考え方）。"""
    a = bot.act(env)
    LIB.swb_env_eval.restype, LIB.swb_env_eval.argtypes = C.c_void_p, [C.c_void_p, C.c_void_p, C.c_void_p]
    LIB.swb_teacher_last_q.argtypes = [C.c_void_p, C.POINTER(C.c_int), C.POINTER(C.c_float), C.c_int]
    p = LIB.swb_env_eval(env, None, None)
    kind = {x["action"]: x["desc"]["type"] for x in json.loads(C.string_at(p))}
    LIB.swb_free_string(p)
    if kind.get(a) != "end_turn":
        return a
    ids, q = (C.c_int * 128)(), (C.c_float * 128)()
    qs = {ids[i]: q[i] for i in range(LIB.swb_teacher_last_q(bot.t, ids, q, 128))}
    best = max((x for x in qs if kind.get(x) in ("play", "play_special")), key=qs.get, default=None)
    return best if best is not None and a in qs and qs[a] > -0.95 and qs[best] >= qs[a] - margin else a


def match(job):
    spec, foe_spec, mine, foe, decks, seed, first = job
    sides = [(spec, mine), (foe_spec, foe)]
    pair = [(sorted(decks[n]["cards"]), decks[n]["class_id"]) for _, n in sides]
    game = R.sc.new_game(*pair[0], *pair[1], seed, first)
    env = LIB.swb_game_new(D.ids(pair[0][0]), pair[0][1], D.ids(pair[1][0]), pair[1][1], seed, first)
    bots = [make(s, seed * 2 + i + 1, n, pair[1 - i][1], pair[1 - i][0]) for i, (s, n) in enumerate(sides)]
    A.HISTORY.clear()
    A.DECKS[:] = [list(pair[0][0]), list(pair[1][0])]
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
        A.record(game, seat, a)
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
    ap.add_argument("--second", action="store_true", help="mine がいつも後攻。--games がそのまま後攻の局数になる")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--save")
    x = ap.parse_args()
    decks = json.loads(Path(x.decks).read_text(encoding="utf-8"))
    foes = [n for n in decks if n != x.mine and (not x.only or n in x.only.split(","))]
    # match の first は先に動く席（mine は席 0）なので、1 なら mine が後攻
    pick = (lambda g: (g, 1)) if x.second else (lambda g: (g // 2, g % 2))
    jobs = [(a, x.foe, x.mine, foes[k % len(foes)], decks, x.seed + k, first) for k, first in map(pick, range(x.games)) for a in x.a]
    rows, keep = defaultdict(list), []
    t0 = time.time()
    with ProcessPoolExecutor(x.workers, initializer=start) as pool:
        for spec, foe, first, winner, turn, obs, seats in pool.map(match, jobs):
            rows[spec].append((foe, first, winner == 0))
            if winner is not None:
                keep.append((obs, np.where(seats == winner, 1, -1)))
    for spec, r in rows.items():
        w = [k[2] for k in r]
        print(f"{x.mine} {spec}: {sum(w)}/{len(w)} = {np.mean(w):.0%}  " + " ".join(
            f"{t} {np.mean(q):.0%}" for i, t in enumerate(("先攻", "後攻")) if (q := [k[2] for k in r if k[1] == i])))
        if len(rows) > 1:
            print("   局ごと:", "".join("o" if v else "." for v in w))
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
