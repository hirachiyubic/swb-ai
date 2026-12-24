"""ルールBot同士を対局させ、手本の局面を集める（段階11の1つ目の学習用）。

    python -B gen_games.py --bundle bundle11.json --decks set11_decks.json --games 40000 --out /content/games

1 ファイル = --chunk 局。中身は obs（uint8[1792]）・mask（uint8[112]）・action・outcome（その手番の側が勝ち +1 / 負け -1）。
合法手が 1 つしかない局面は入れない。途中で止めても、同じコマンドで残りだけ作る。
"""
import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "stage10"):
    if (p / "rulebot.py").exists():
        sys.path.insert(0, str(p))
        break
import plans  # noqa: E402
import rulebot  # noqa: E402

sc = rulebot.sc
BOOK = DECKS = None


def start(bundle, decks):
    global BOOK, DECKS
    sc.load_bundle(str(bundle))
    BOOK = rulebot.CardBook(str(bundle))
    DECKS = [d for d in json.loads(Path(decks).read_text(encoding="utf-8"))["decks"] if d["plan"]]  # 方針のある第11弾のデッキだけ


def bot(deck):
    return rulebot.RuleBot(BOOK, plans.load()[deck["plan"]]["plan"])


def chunk(k, games, seed, out):
    rng = random.Random(seed * 1_000_003 + k)
    rows = {"obs": [], "mask": [], "action": [], "outcome": []}
    for g in range(games):
        pair = [rng.choice(DECKS), rng.choice(DECKS)]
        seats = []

        def note(game, seat, action):
            legal = game.legal_actions()
            if len(legal) > 1:
                m = np.zeros(112, np.uint8)
                m[legal] = 1
                rows["obs"].append(np.frombuffer(game.observation_v4(), np.uint8))
                rows["mask"].append(m)
                rows["action"].append(action)
                seats.append(seat)

        winner, _ = rulebot.play_game([bot(d) for d in pair], [(d["card_ids"], d["class_id"]) for d in pair],
                                      rng.randrange(2 ** 40), g % 2, on_step=note)
        rows["outcome"] += [0 if winner is None else (1 if s == winner else -1) for s in seats]
    path = Path(out) / f"games_{k:05d}.npz"
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, obs=np.stack(rows["obs"]), mask=np.stack(rows["mask"]), action=np.array(rows["action"], np.int16), outcome=np.array(rows["outcome"], np.int8))
    os.replace(tmp, path)
    return len(rows["action"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--decks", type=Path, required=True)
    ap.add_argument("--games", type=int, default=40000)
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    x = ap.parse_args()
    x.out.mkdir(parents=True, exist_ok=True)
    todo = [k for k in range(x.games // x.chunk) if not (x.out / f"games_{k:05d}.npz").exists()]
    began, total = time.time(), 0
    print(f"{len(todo) * x.chunk:,} 局を {x.workers} 個のプロセスで作ります", flush=True)
    with ProcessPoolExecutor(x.workers, initializer=start, initargs=(x.bundle, x.decks)) as ex:
        for i, f in enumerate(as_completed([ex.submit(chunk, k, x.chunk, x.seed, x.out) for k in todo]), 1):
            total += f.result()
            if i % 10 == 0 or i == len(todo):
                print(f"  {i * x.chunk:,} 局・{total:,} 局面（{i * x.chunk / (time.time() - began):,.0f} 局/秒）", flush=True)


if __name__ == "__main__":
    main()
