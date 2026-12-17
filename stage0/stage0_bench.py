"""段階0: swb-core でネメシス40枚ミラーを回し、CPU速度を測る。

    python -B stage0_bench.py --core /path/to/swb-core [--threads 1,2,4] [--envs 1024] [--steps 500]

--core は swb-core リポジトリ（data/bundle.json があるディレクトリ）。
出力は JSON（標準出力）。
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import swb_core as sc

# SV AiRENA 1位 Nemesis-Champ と同じ40枚（2026-12-16 時点、cardId: 枚数）
NEMESIS_DECK = {
    10503210: 3, 10573310: 3, 10574120: 3, 10874110: 2, 10874120: 3,
    10974120: 2, 11002110: 1, 11003210: 3, 11071110: 3, 11072110: 3,
    11072310: 2, 11073110: 3, 11073310: 3, 11074110: 3, 11074120: 3,
}
NEMESIS_CLASS = 7  # swb-core の class_id（fixtures の portal = 7）


def deck_ids() -> list[int]:
    ids = [cid for cid, n in NEMESIS_DECK.items() for _ in range(n)]
    assert len(ids) == 40
    return ids


def single_games(n: int, seed: int) -> dict:
    """Game API で n 試合をランダム手で完走させ、終局・勝者・ターン数を確認する。"""
    ids = deck_ids()
    rng = random.Random(seed)
    winners, turns, steps, truncs = [], [], [], 0
    t0 = time.perf_counter()
    for i in range(n):
        g = sc.Game(ids, NEMESIS_CLASS, ids, NEMESIS_CLASS, seed + i)
        g.reset(seed + i)
        k = 0
        while True:
            acts = g.legal_actions()
            _, term, trunc = g.step(rng.choice(acts))
            k += 1
            if term or trunc:
                truncs += int(bool(trunc))
                break
        winners.append(g.winner)
        turns.append(g.turn)
        steps.append(k)
    dt = time.perf_counter() - t0
    return {
        "games": n,
        "seconds": dt,
        "games_per_sec": n / dt,
        "truncated": truncs,
        "winner_counts": {str(w): winners.count(w) for w in sorted(set(winners), key=str)},
        "mean_turns": float(np.mean(turns)),
        "mean_actions_per_game": float(np.mean(steps)),
    }


def batch_bench(envs: int, threads: int, steps: int, seed: int, obs: str) -> dict:
    """BatchEnv（Rust 並列）でランダム合法手の自己対戦スループットを測る。rl_bench.py と同じ負荷。"""
    ids = deck_ids()
    pairs = [(ids, NEMESIS_CLASS, ids, NEMESIS_CLASS)] * envs
    env = sc.BatchEnv(pairs, list(range(1, envs + 1)), threads)
    width = sc.ACTION_SIZE
    if obs == "v4":
        pub, priv = sc.OBS_V4_SIZE, sc.ORACLE_V4_SIZE
        reset, step = env.reset_rl_v4_into, env.step_rl_v4_into
    else:
        pub, priv = sc.OBS_V3_SIZE, sc.ORACLE_OBS_SIZE
        reset, step = env.reset_rl_into, env.step_rl_into
    o = np.zeros(envs * pub, np.uint8)
    orc = np.zeros(envs * priv, np.uint8)
    mask = np.zeros(envs * width, np.uint8)
    rew = np.zeros(envs, np.float32)
    done = np.zeros(envs, np.uint8)
    dp = np.zeros(envs, np.uint8)
    reset(o, orc, mask, dp)
    rng = np.random.default_rng(seed)
    m2 = mask.reshape(envs, width)
    tables = [rng.integers(1, 256, size=m2.shape, dtype=np.uint8) for _ in range(8)]
    act = np.zeros(envs, np.int64)
    finished, eng = 0, 0.0
    t0 = time.perf_counter()
    for k in range(steps):
        np.argmax(m2 * tables[k % 8], axis=1, out=act)
        t1 = time.perf_counter()
        step(act, o, orc, mask, rew, done, dp)
        eng += time.perf_counter() - t1
        finished += int(done.sum())
        errs = bytes(env.errors())
        if errs.count(0) != envs:
            raise RuntimeError(f"step {k + 1}: error codes {sorted(set(errs))}")
    dt = time.perf_counter() - t0
    total = envs * steps
    return {
        "obs": obs, "envs": envs, "threads": env.threads, "steps": total,
        "seconds": dt,
        "steps_per_sec": total / dt,
        "engine_steps_per_sec": total / eng,
        "episodes_finished": finished,
        "games_per_sec": finished / dt,
        "steps_per_game": total / max(finished, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=Path, required=True)
    ap.add_argument("--threads", default="")
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--single-games", type=int, default=200)
    ap.add_argument("--obs", choices=("v3", "v4"), default="v4")
    a = ap.parse_args()

    cpus = os.cpu_count() or 1
    threads = [int(t) for t in a.threads.split(",")] if a.threads else sorted({1, max(1, cpus // 2), cpus})
    cards, rules, digest = sc.load_bundle(str((a.core / "data" / "bundle.json").resolve()))
    out = {
        "swb_core": sc.version(),
        "bundle_sha256": digest,
        "cards": cards, "rules": rules,
        "cpu_count": cpus,
        "cpu": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "single": single_games(a.single_games, 1000),
        "batch": [],
    }
    print(json.dumps({"single": out["single"]}, ensure_ascii=False), flush=True)
    for t in threads:
        r = batch_bench(a.envs, t, a.steps, 7, a.obs)
        out["batch"].append(r)
        print(json.dumps(r), flush=True)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
