"""段階2: swb-core 付属の探索 Bot（Teacher）同士のネメシスミラーで BC 用の棋譜を作る。

    python -B gen_bc.py --core /path/to/swb-core --out /path/to/bc/data --shards 50 [--workers 8] [--max-minutes 170]

1シャード = --games-per-shard 局（既定 100）。シャードは shard_00000.npz のように番号で保存し、
既にあるシャードは飛ばすので、Colab が切れても同じコマンドで続きから再開できる。
各シャードの中身（N = 記録した局面数）:
    obs     uint8   [N, 1792]  手番側の公開観察 V4（相手の手札・山札は含まない）
    mask    uint8   [N, 112]   合法手マスク
    action  uint8   [N]        Teacher が選んだ手（112 次元の番号）
    q       float16 [N, 112]   Teacher の手ごとの評価値（-1〜1、評価していない手は NaN）
    outcome int8    [N]        その局の結果（手番側から見て 勝ち +1 / 負け -1 / 引き分け・打ち切り 0）
    turn, seat, game           ターン数・席・シャード内の局番号
合法手が1つしかない局面と、Teacher が「自明」と判定した局面は記録しない。
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import swb_core as sc

NEMESIS_DECK = {
    10503210: 3, 10573310: 3, 10574120: 3, 10874110: 2, 10874120: 3,
    10974120: 2, 11002110: 1, 11003210: 3, 11071110: 3, 11072110: 3,
    11072310: 2, 11073110: 3, 11073310: 3, 11074110: 3, 11074120: 3,
}
NEMESIS_CLASS = 7
A = 112
OBS = 1792


def deck_ids() -> list[int]:
    return [cid for cid, n in sorted(NEMESIS_DECK.items()) for _ in range(n)]


def play_game(seed: int, teachers, max_steps: int = 3000):
    """1局打って、記録した局面の列と勝者を返す。"""
    ids = deck_ids()
    g = sc.Game(ids, NEMESIS_CLASS, ids, NEMESIS_CLASS, seed)
    g.reset(seed)
    rows = []
    for _ in range(max_steps):
        acts = g.legal_actions()
        seat = g.decision_player
        if len(acts) == 1:
            action = acts[0]
        else:
            info = teachers[seat].analyze(g)
            action = int(info["action"])
            if not info.get("trivial", False):
                q = np.full(A, np.nan, np.float16)
                for a, v in info["q"]:
                    q[a] = v
                rows.append((
                    np.frombuffer(g.observation_v4(), np.uint8).copy(),
                    np.frombuffer(g.mask(), np.uint8).copy(),
                    action, q, g.turn, seat,
                ))
        _, term, trunc = g.step(action)
        if term or trunc:
            return rows, (g.winner if term else None)
    return rows, None


def make_shard(args_tuple) -> dict:
    shard, out, games, worlds, beam, base_seed, core = args_tuple
    path = Path(out) / f"shard_{shard:05d}.npz"
    if path.exists():
        return {"shard": shard, "skipped": True}
    sc.load_bundle(str(Path(core) / "data" / "bundle.json"))
    seed0 = base_seed * 1_000_003 + shard * games
    teachers = [sc.Teacher(worlds=worlds, beam=beam, seed=seed0 + 1), sc.Teacher(worlds=worlds, beam=beam, seed=seed0 + 2)]
    cols = {k: [] for k in ("obs", "mask", "action", "q", "outcome", "turn", "seat", "game")}
    wins = [0, 0, 0]
    t0 = time.perf_counter()
    for gi in range(games):
        rows, winner = play_game(seed0 + gi, teachers)
        wins[2 if winner is None else winner] += 1
        for obs, mask, action, q, turn, seat in rows:
            cols["obs"].append(obs)
            cols["mask"].append(mask)
            cols["action"].append(action)
            cols["q"].append(q)
            cols["outcome"].append(0 if winner is None else (1 if winner == seat else -1))
            cols["turn"].append(min(turn, 255))
            cols["seat"].append(seat)
            cols["game"].append(gi)
    arrays = {
        "obs": np.stack(cols["obs"]).astype(np.uint8),
        "mask": np.stack(cols["mask"]).astype(np.uint8),
        "action": np.asarray(cols["action"], np.uint8),
        "q": np.stack(cols["q"]).astype(np.float16),
        "outcome": np.asarray(cols["outcome"], np.int8),
        "turn": np.asarray(cols["turn"], np.uint8),
        "seat": np.asarray(cols["seat"], np.uint8),
        "game": np.asarray(cols["game"], np.uint16),
    }
    assert arrays["obs"].shape[1] == OBS and arrays["mask"].shape[1] == A
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)  # 書き終わったものだけが shard_*.npz になる
    return {"shard": shard, "games": games, "samples": len(cols["action"]), "seconds": time.perf_counter() - t0,
            "first_wins": wins[0], "second_wins": wins[1], "no_result": wins[2]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shards", type=int, default=10, help="作るシャードの総数（既にある分は飛ばす）")
    ap.add_argument("--games-per-shard", type=int, default=100)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--worlds", type=int, default=2, help="Teacher の相手手札サンプル数")
    ap.add_argument("--beam", type=int, default=8, help="Teacher の自ターン内ビーム幅")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-minutes", type=float, default=0, help="この時間を過ぎたら新しいシャードを始めない（0 = 無制限）")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meta = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    meta["swb_core"] = sc.version() if callable(getattr(sc, "version", None)) else str(getattr(sc, "version", ""))
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1))

    todo = [s for s in range(args.shards) if not (args.out / f"shard_{s:05d}.npz").exists()]
    print(f"未作成 {len(todo)} / {args.shards} シャード、workers={args.workers}", flush=True)
    deadline = time.time() + args.max_minutes * 60 if args.max_minutes > 0 else None
    jobs = [(s, str(args.out), args.games_per_shard, args.worlds, args.beam, args.seed, str(args.core)) for s in todo]
    done = samples = 0
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=4) as pool:
        pending = iter(jobs)
        running = []
        while True:
            while len(running) < args.workers and (deadline is None or time.time() < deadline):
                job = next(pending, None)
                if job is None:
                    break
                running.append(pool.apply_async(make_shard, (job,)))
            if not running:
                break
            running[0].wait()
            r = running.pop(0).get()
            if not r.get("skipped"):
                done += 1
                samples += r["samples"]
                print(json.dumps(r), flush=True)
    hours = (time.time() - t0) / 3600
    print(json.dumps({"new_shards": done, "new_samples": samples, "hours": round(hours, 3),
                      "samples_per_hour": round(samples / hours) if hours > 0 else None}), flush=True)


if __name__ == "__main__":
    main()
