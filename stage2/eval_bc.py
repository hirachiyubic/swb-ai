"""段階2: 学習した BC 方策を swb-core で対戦させて強さを測る（CPU で十分）。

    python -B eval_bc.py --core /path/to/swb-core --model /path/to/bc/ckpt/best.pt [--games 100] [--opponents random,teacher:2:8]

方策は合法手の中でロジット最大の手を選ぶ（Greedy）。各相手と先後入れ替えで games×2 局。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import swb_core as sc

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_bc import NEMESIS_CLASS, deck_ids  # noqa: E402
from train_bc import BCNet  # noqa: E402


class PolicyBot:
    def __init__(self, path: Path):
        ck = torch.load(path, map_location="cpu")
        a = ck["args"]
        self.net = BCNet(a["hidden"], a["hidden2"]).eval()
        self.net.load_state_dict(ck["model"])

    @torch.no_grad()
    def act(self, g, acts):
        obs = torch.from_numpy(np.frombuffer(g.observation_v4(), np.uint8).astype(np.float32))[None]
        logits, _ = self.net(obs)
        lg = logits[0].numpy()
        return max(acts, key=lambda a: lg[a])


def opponent(spec: str, seed: int):
    if spec == "random":
        rng = random.Random(seed)
        return lambda g, acts: rng.choice(acts)
    parts = spec.split(":")
    t = sc.Teacher(worlds=int(parts[1]) if len(parts) > 1 else 2, beam=int(parts[2]) if len(parts) > 2 else 8, seed=seed)
    return lambda g, acts: t.act(g)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--games", type=int, default=100, help="相手1種あたりのペア数（先後入れ替えで2倍の局数）")
    ap.add_argument("--opponents", default="random,teacher:2:8")
    ap.add_argument("--decks", type=Path, help="相手デッキ一覧（data/opponent_decks.json）。省略時はネメシスミラー")
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()
    sc.load_bundle(str(args.core / "data" / "bundle.json"))
    bot = PolicyBot(args.model)
    ids = deck_ids()
    decks = json.loads(args.decks.read_text(encoding="utf-8"))["decks"] if args.decks else [
        {"class_id": NEMESIS_CLASS, "class_name": "ネメシス(ミラー)", "card_ids": ids}]
    report = {"model": str(args.model), "decks": len(decks)}
    for spec in args.opponents.split(","):
        opp = opponent(spec, args.seed)
        wins = games = 0
        per_class: dict[str, list[int]] = {}
        t0 = time.time()
        for i in range(args.games):
            d = decks[i % len(decks)]
            for me in (0, 1):
                seed = args.seed + i
                pair = [(ids, NEMESIS_CLASS), (d["card_ids"], d["class_id"])]
                if me == 1:
                    pair.reverse()
                g = sc.Game(pair[0][0], pair[0][1], pair[1][0], pair[1][1], seed)
                g.reset(seed)
                for _ in range(3000):
                    acts = g.legal_actions()
                    a = bot.act(g, acts) if g.decision_player == me else opp(g, acts)
                    _, term, trunc = g.step(a)
                    if term or trunc:
                        break
                won = int(g.winner == me)
                games += 1
                wins += won
                pc = per_class.setdefault(d.get("class_name", str(d["class_id"])), [0, 0])
                pc[0] += won
                pc[1] += 1
            if (i + 1) % 10 == 0 or i + 1 == args.games:
                el = time.time() - t0
                left = el / games * (2 * args.games - games)
                print(f"  {spec}: {games}/{2 * args.games} 局｜{wins} 勝（{wins / games:.1%}）｜経過 {el / 60:.0f} 分・残り約 {left / 60:.0f} 分", flush=True)
        report[spec] = {"games": games, "wins": wins, "win_rate": wins / games, "seconds": round(time.time() - t0, 1),
                        "by_class": {k: {"games": v[1], "wins": v[0], "win_rate": round(v[0] / v[1], 3)} for k, v in per_class.items()}}
        print(json.dumps({spec: report[spec]}, ensure_ascii=False), flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
