"""段階3: 方策（BC / PPO の .pt）を探索 Bot（Teacher）やランダムと対戦させて強さを測る。CPU を全コア使う。

    python -B eval_ppo.py --core /path/to/swb-core --model run/policy_latest.pt,run/anchor.pt [--pairs 105] [--opponents teacher:2:8,random]

自分は --my-deck（既定 Nightmare-Champ）、相手は data/opponent_decks.json の 21 デッキを順番に、先後入れ替えで pairs×2 局。
方策は合法手の中でロジット最大の手（Greedy）。--model はカンマ区切りで複数並べると、同じ対局（同じシード・デッキ）で比べる。
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _setup(core: str):
    for p in (HERE, HERE.parent / "stage2"):
        if (p / "train_bc.py").exists():
            sys.path.insert(0, str(p))
    import swb_core as sc
    import torch
    torch.set_num_threads(1)
    sc.load_bundle(str(Path(core) / "data" / "bundle.json"))
    return sc, torch


def play_pair(job):
    core, model, spec, me_deck, opp_deck, seed = job
    sc, torch = _setup(core)
    from train_ppo import load_net
    net = load_net(Path(model), "cpu").eval()
    out = []
    for me in (0, 1):
        if spec == "random":
            rng = random.Random(seed * 2 + me)
            opp = lambda g, acts: rng.choice(acts)  # noqa: E731
        else:
            parts = spec.split(":")
            t = sc.Teacher(worlds=int(parts[1]) if len(parts) > 1 else 2, beam=int(parts[2]) if len(parts) > 2 else 8, seed=seed * 2 + me)
            opp = lambda g, acts: t.act(g)  # noqa: E731
        pair = [me_deck, opp_deck] if me == 0 else [opp_deck, me_deck]
        g = sc.Game(pair[0][0], pair[0][1], pair[1][0], pair[1][1], seed)
        g.reset(seed)
        for _ in range(4000):
            acts = g.legal_actions()
            if g.decision_player == me:
                with torch.no_grad():
                    o = torch.from_numpy(np.frombuffer(g.observation_v4(), np.uint8).astype(np.float32))[None]
                    lg = net(o)[0][0].numpy()
                a = max(acts, key=lambda x: lg[x])
            else:
                a = opp(g, acts)
            _, term, trunc = g.step(a)
            if term or trunc:
                break
        out.append((me, 0 if g.winner is None else (1 if g.winner == me else -1)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=Path, required=True)
    ap.add_argument("--model", required=True, help="方策の .pt（カンマ区切りで複数可）")
    ap.add_argument("--decks", type=Path, default=HERE.parent / "data" / "opponent_decks.json")
    ap.add_argument("--my-deck", default="Nightmare-Champ")
    ap.add_argument("--my-deck-file", type=Path, help="--my-deck をこの一覧から探す（相手の一覧に無いデッキを持たせるとき）")
    ap.add_argument("--pairs", type=int, default=105, help="相手ごとのペア数（先後入れ替えで 2 倍の局数）")
    ap.add_argument("--opponents", default="teacher:2:8,random")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out", type=Path, help="結果 JSON の保存先")
    args = ap.parse_args()
    sys.path.insert(0, str(HERE))
    sc, _ = _setup(str(args.core))
    from train_ppo import Decks
    decks = Decks(args.decks, args.my_deck, "uniform", 200, random.Random(0), me_from=args.my_deck_file)
    me = (decks.me[0], decks.me[1])
    report = {"my_deck": decks.me[2], "pairs": args.pairs, "models": {}}
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for model in args.model.split(","):
            res = {}
            for spec in args.opponents.split(","):
                t0 = time.time()
                jobs = [(str(args.core), model, spec, me, tuple(decks.pool[i % len(decks.pool)][:2]), args.seed + i) for i in range(args.pairs)]
                wins = games = 0
                seat = {0: [0, 0], 1: [0, 0]}
                by_class: dict[str, list[int]] = {}
                for i, rows in enumerate(pool.imap(play_pair, jobs)):
                    cls = decks.pool[i % len(decks.pool)][3]
                    for s, r in rows:
                        games += 1
                        wins += r == 1
                        seat[s][0] += r == 1
                        seat[s][1] += 1
                        bc = by_class.setdefault(cls, [0, 0])
                        bc[0] += r == 1
                        bc[1] += 1
                res[spec] = {"games": games, "win_rate": round(wins / games, 4),
                             "seat0": round(seat[0][0] / max(1, seat[0][1]), 4), "seat1": round(seat[1][0] / max(1, seat[1][1]), 4),
                             "by_class": {k: round(v[0] / v[1], 3) for k, v in by_class.items()}, "seconds": round(time.time() - t0, 1)}
                print(f"{Path(model).name} 対 {spec}: {wins}/{games} 勝（{wins / games:.1%}、席0 {res[spec]['seat0']:.1%}・席1 {res[spec]['seat1']:.1%}）"
                      f"｜{res[spec]['seconds']:.0f} 秒", flush=True)
            report["models"][model] = res
    text = json.dumps(report, ensure_ascii=False, indent=1)
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
