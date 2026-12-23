"""段階4: 「探索＋ネット」同士、または「探索＋ネット」対「探索だけ（Teacher）」で対戦させて強さを測る。

    python -B eval_exit.py --core /path/to/swb-core --a run/iter_002/model.pt --b run/iter_001/model.pt [--pairs 84] [--threads 12]
    python -B eval_exit.py --core /path/to/swb-core --a run/iter_002/model.pt --b teacher

- 自分（--a 側）は --my-deck（既定 Nightmare-Champ）、相手（--b 側）は opponent_decks.json の 21 デッキを順番に。
  各ペアは同じシードで先後を入れ替えて 2 局。--b teacher はネットなしの探索（これまでの「探索 Bot」）。
- 両側とも Teacher worlds×beam（既定 2/8）。ネットがある側は葉の評価をネットの価値にする（--alpha）。
- 結果（勝率・席別・クラス別）を表示し、--out に JSON で保存。
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from pathlib import Path

import swb_core as sc
import torch

from exit_common import CLASS_NAMES, Decks, NetEval, bundle_path, load_model, make_teacher, outcome_for, prepare_net


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=Path, required=True)
    ap.add_argument("--a", required=True, help="自分側のネット（.pt か .onnx）。teacher ならネットなし")
    ap.add_argument("--b", default="teacher", help="相手側のネット（.pt か .onnx）。teacher ならネットなし")
    ap.add_argument("--decks", type=Path, default=Path(__file__).resolve().parent.parent / "data" / "opponent_decks.json")
    ap.add_argument("--my-deck", default="Nightmare-Champ")
    ap.add_argument("--my-deck-file", type=Path, help="--my-deck をこの一覧から探す（相手の一覧に無いデッキを持たせるとき）")
    ap.add_argument("--pairs", type=int, default=84, help="ペア数（先後入れ替えで 2 倍の局数。21 の倍数だとデッキが均等）")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--worlds", type=int, default=2)
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--worlds-a", type=int, help="自分側だけ探索を深くする（長考の確認用）。省略時は --worlds")
    ap.add_argument("--beam-a", type=int, help="自分側だけのビーム幅。省略時は --beam")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--swap-decks", type=int, default=0, help="1 = デッキの持ち主も入れ替える（1 ペア 4 局）。モデル同士の優劣だけを見るとき用で、互角なら 50% になる。"
                    "0 だと --a 側がいつも自分のデッキを持つので、互角でも 50% にならない")
    ap.add_argument("--max-minutes", type=float, default=0, help="この時間を過ぎたら新しいペアを始めない（0 = 無制限）")
    ap.add_argument("--seed", type=int, default=24680)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    sc.load_bundle(bundle_path(args.core))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() // 4))
    decks = Decks(args.decks, args.my_deck, {}, weighting="uniform", me_from=args.my_deck_file)
    models = {side: (None if spec == "teacher" else prepare_net(load_model(spec), device)) for side, spec in (("a", args.a), ("b", args.b))}
    if args.max_minutes:
        stop_at = time.time() + args.max_minutes * 60
    else:
        stop_at = float("inf")
    jobs = list(range(args.pairs))
    lock = threading.Lock()
    res: list[tuple[int, int, int, int]] = []  # (相手デッキ番号, 自分の席, 後攻なら 1, 結果)
    errors = []
    think_a: list[float] = []  # 自分側の 1 手の思考秒
    wa = args.worlds_a or args.worlds
    ba = args.beam_a or args.beam

    def worker(tid: int) -> None:
        nets = {s: (NetEval(sc, m, device) if m is not None else None) for s, m in models.items()}
        while True:
            with lock:
                if not jobs or time.time() > stop_at:
                    return
                i = jobs.pop(0)
            d = decks.pool[i % len(decks.pool)]
            seed = args.seed + i
            for me, swap in [(0, 0), (1, 0)] + ([(0, 1), (1, 1)] if args.swap_decks else []):
                da, db = (d, decks.me) if swap else (decks.me, d)
                ta = make_teacher(sc, wa, ba, seed * 4 + me, nets["a"], args.alpha)
                tb = make_teacher(sc, args.worlds, args.beam, seed * 4 + 2 + me, nets["b"], args.alpha)
                pair = [(da[0], da[1]), (db[0], db[1])] if me == 0 else [(db[0], db[1]), (da[0], da[1])]
                g = sc.Game(pair[0][0], pair[0][1], pair[1][0], pair[1][1], seed)
                g.reset(seed)
                second = int(g.decision_player != me)  # 最初に手番が来るのは先攻。席 0 が先攻とは限らない（種で決まる）
                try:
                    for _ in range(4000):
                        acts = g.legal_actions()
                        if len(acts) == 1:
                            a = acts[0]
                        elif g.decision_player == me:
                            t1 = time.perf_counter()
                            a = ta.act(g)
                            dt = time.perf_counter() - t1
                            with lock:
                                think_a.append(dt)
                        else:
                            a = tb.act(g)
                        _, term, trunc = g.step(a)
                        if term or trunc:
                            break
                    r = outcome_for(g.winner if g.terminated else None, me)
                except Exception as e:
                    with lock:
                        errors.append(f"{type(e).__name__}: {e}")
                    continue
                with lock:
                    res.append((i % len(decks.pool), me, second, r))

    t0 = time.time()
    ths = [threading.Thread(target=worker, args=(k,), daemon=True) for k in range(args.threads)]
    for th in ths:
        th.start()
    total = args.pairs * (4 if args.swap_decks else 2)
    while any(th.is_alive() for th in ths):
        time.sleep(5)
        with lock:
            done = len(res)
        if done and int(time.time() - t0) % 300 < 5:
            print(f"  {done}/{total} 局（{time.time() - t0:.0f} 秒）", flush=True)
    wins = sum(r == 1 for *_, r in res)
    games = len(res)
    by_class: dict[str, list[int]] = {}
    seat = {0: [0, 0], 1: [0, 0]}
    turn = {0: [0, 0], 1: [0, 0]}  # 0 = 先攻、1 = 後攻
    by_class_turn: dict[str, list[list[int]]] = {}  # クラス → [先攻の [勝, 局], 後攻の [勝, 局]]
    for di, me, second, r in res:
        cls = CLASS_NAMES.get(decks.pool[di][1], str(decks.pool[di][1]))
        bc = by_class.setdefault(cls, [0, 0])
        bc[0] += r == 1; bc[1] += 1
        seat[me][0] += r == 1; seat[me][1] += 1
        cs = by_class_turn.setdefault(cls, [[0, 0], [0, 0]])[second]
        cs[0] += r == 1; cs[1] += 1
        turn[second][0] += r == 1; turn[second][1] += 1
    wr = wins / max(1, games)
    se = (wr * (1 - wr) / max(1, games)) ** 0.5
    out = {"a": args.a, "b": args.b, "games": games, "win_rate": round(wr, 4), "stderr": round(se, 4),
           "seat0": round(seat[0][0] / max(1, seat[0][1]), 4), "seat1": round(seat[1][0] / max(1, seat[1][1]), 4),
           "by_class": {k: round(v[0] / v[1], 3) for k, v in by_class.items()}, "by_class_turn": by_class_turn,
           "first": round(turn[0][0] / max(1, turn[0][1]), 4), "second": round(turn[1][0] / max(1, turn[1][1]), 4), "errors": len(errors),
           "swap_decks": bool(args.swap_decks), "search": f"{args.worlds}/{args.beam}", "search_a": f"{wa}/{ba}",
           "think_a_median": round(sorted(think_a)[len(think_a) // 2], 4) if think_a else None,
           "think_a_p99": round(sorted(think_a)[int(len(think_a) * 0.99)], 3) if think_a else None,
           "think_a_max": round(max(think_a), 3) if think_a else None, "alpha": args.alpha, "seconds": round(time.time() - t0, 1)}
    name = lambda s: "探索だけ" if s == "teacher" else f"探索＋{Path(s).parent.name}/{Path(s).name}"  # noqa: E731
    print(f"{name(args.a)} 対 {name(args.b)}: {wins}/{games} 勝（{wr:.1%} ± {se:.1%}、先攻 {out['first']:.1%}・後攻 {out['second']:.1%}）｜"
          f"{out['seconds']:.0f} 秒", flush=True)
    if think_a:
        print(f"自分側（探索 {wa}/{ba}）の 1 手: 中央値 {out['think_a_median']:.3f} 秒・99% {out['think_a_p99']:.2f} 秒・最大 {out['think_a_max']:.2f} 秒（{args.threads} スレッド同時）", flush=True)
    print("クラス別: " + "、".join(f"{k} {v:.0%}" for k, v in out["by_class"].items()), flush=True)
    if errors:
        print(f"失敗 {len(errors)} 局（例: {errors[0]}）", flush=True)
    if args.out:
        args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
