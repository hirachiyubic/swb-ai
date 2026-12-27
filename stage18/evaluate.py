"""強さの測定：自分は focus の 40 枚、相手は --rival が打つ（先読みなし）。同じ種なら、同じデッキ・同じ引きで比べられる。

    python -B evaluate.py --focus focus_nightmare6.json --rival v4.pt --games 4000 v3.pt v4.pt RUN/steps/step_0010.0M.pt [--out eval.jsonl]
"""
import argparse
import json
import os
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("models", type=Path, nargs="+")
ap.add_argument("--focus", default="focus_nightmare6.json")
ap.add_argument("--rival", type=Path, default=Path(__file__).resolve().parent / "v4.pt")
ap.add_argument("--games", type=int, default=4000)
ap.add_argument("--seed", type=int, default=4242)
ap.add_argument("--out", type=Path)
x = ap.parse_args()
from common import *  # noqa: E402,F403

torch.set_num_threads(os.cpu_count())
load_bundle()
rival = Actor(net_of(x.rival), os.cpu_count())
for f in x.models:
    t = time.time()
    r = duel(Actor(net_of(f), os.cpu_count()), rival, CPU, games=x.games, seed=x.seed, focus=focus_of(x.focus))
    row = {"model": str(f), "rival": x.rival.name, "focus": x.focus, "seed": x.seed, **{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, "sec": round(time.time() - t)}
    print(json.dumps(row, ensure_ascii=False), flush=True)
    if x.out:
        with open(x.out, "a") as h:
            h.write(json.dumps(row, ensure_ascii=False) + "\n")
