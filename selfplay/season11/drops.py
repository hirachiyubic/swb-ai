"""負けた対局で、AI の見立て（手番の初めに選んだ手の評価値）がどこで崩れたかを並べる。

    python -B selfplay/season11/drops.py BOTフォルダ モデル states/*.jsonl [--search 8/32]
"""
import argparse
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import passes


def look(line):
    import ctypes as C
    s = json.loads(line)
    D, L = passes.D, passes.L
    env = L.swb_env_open(line.encode())
    bot = D.Bot(L, SEARCH, 1, passes.M, 0.5, s["opp"]["class_id"], s["opp"]["deck_list"])
    bot.act(env)
    ids, q = (C.c_int * 128)(), (C.c_float * 128)()
    k = L.swb_teacher_last_q(bot.t, ids, q, 128)
    bot.close()
    L.swb_env_free(env)
    return max(q[:k], default=None)


def start(model, search):
    global SEARCH
    SEARCH = search
    passes.start(model, "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bot")
    ap.add_argument("model")
    ap.add_argument("states", nargs="+")
    ap.add_argument("--search", default="8/32")
    ap.add_argument("--all", action="store_true", help="勝った対局も並べる")
    x = ap.parse_args()
    jobs, label = [], []
    for f in x.states:
        end = json.loads(Path(f).read_text(encoding="utf-8").splitlines()[-1])
        if not x.all and (end["status"] != "finished" or end["battle"]["winner"] in (None, end["yourSeat"])):
            continue
        r = subprocess.run(["dotnet", "swbai.dll", "specs", "--states", os.path.abspath(f)], cwd=x.bot, capture_output=True, text=True, check=True)
        seen = set()
        for line in r.stdout.splitlines():
            s = json.loads(line)
            t = s["me"]["turns_started"]
            if t and t not in seen:
                seen.add(t)
                jobs.append(line)
                label.append((Path(f).stem[:8], t, s["me"]["hp"], s["opp"]["hp"]))
    with ProcessPoolExecutor(3, initializer=start, initargs=(x.model, x.search)) as pool:
        qs = list(pool.map(look, jobs, chunksize=4))
    game = None
    for (g, t, a, b), q in zip(label, qs):
        if g != game:
            print(f"\n{g}:", end="")
            game = g
        print(f" {t}T[{a}-{b}] {'勝ち筋' if q is None else f'{q:+.2f}'}", end="")
    print()


if __name__ == "__main__":
    main()
