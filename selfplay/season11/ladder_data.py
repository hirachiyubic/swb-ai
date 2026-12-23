"""実戦で残した state（run_lap.sh の states/）を、価値の学び直しに使う局面（自分の各ターンの初め）と勝敗にする。

    python -B selfplay/season11/ladder_data.py BOTフォルダ 出力.npz states/*.jsonl --class 5
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import swb_core as sc

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bot")
    ap.add_argument("out")
    ap.add_argument("states", nargs="+")
    ap.add_argument("--class", dest="cls", type=int, required=True, help="自分のクラス番号")
    x = ap.parse_args()
    sc.load_bundle(str(ROOT / "data" / "swb_bundle.json"))
    obs, win, game, n = [], [], [], 0
    for f in x.states:
        states = [json.loads(line) for line in Path(f).read_text(encoding="utf-8").splitlines()]
        end = states[-1]
        if end["status"] != "finished" or end["battle"]["winner"] is None:
            continue
        r = subprocess.run(["dotnet", "swbai.dll", "specs", "--states", os.path.abspath(f)], cwd=x.bot, capture_output=True, text=True, check=True)
        specs, seen = [json.loads(line) for line in r.stdout.splitlines()], set()
        if not specs or specs[0]["me"]["class_id"] != x.cls:
            continue
        for s in specs:
            t = s["me"]["turns_started"]
            if t and t not in seen:
                seen.add(t)
                obs.append(np.frombuffer(sc.live_position(json.dumps(s)).observation_v4(), np.uint8))
                win.append(1 if end["battle"]["winner"] == end["yourSeat"] else -1)
                game.append(n)
        n += 1
    np.savez_compressed(x.out, obs=np.stack(obs), win=np.array(win), game=np.array(game))
    print(f"{n}局 {len(obs)}局面 勝率{np.mean([win[game.index(i)] == 1 for i in set(game)]):.0%} -> {x.out}")


if __name__ == "__main__":
    main()
