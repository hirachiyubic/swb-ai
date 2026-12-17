"""段階0: L4 で「CPU の swb-core 対局 + GPU 一括推論」を回したときの実効速度を測る。

    python -B gpu_bench.py --core /content/swb-core --envs 2048 --threads 12 --steps 300

方策は V4 観察（1,792 バイト）→ 112 行動の MLP（約 2.4M パラメータ）。学習はしない。
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import swb_core as sc

from stage0_bench import NEMESIS_CLASS, deck_ids


def make_policy(device):
    m = torch.nn.Sequential(
        torch.nn.Linear(sc.OBS_V4_SIZE, 1024), torch.nn.ReLU(),
        torch.nn.Linear(1024, 512), torch.nn.ReLU(),
        torch.nn.Linear(512, sc.ACTION_SIZE),
    ).to(device).eval()
    return m


def infer_only(model, device, batch, iters=200):
    x = torch.randint(0, 256, (batch, sc.OBS_V4_SIZE), dtype=torch.uint8, device=device)
    with torch.inference_mode():
        for _ in range(10):
            model(x.float() / 255)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x.float() / 255)
        if device.type == "cuda":
            torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return {"batch": batch, "rows_per_sec": batch * iters / dt}


def loop(model, device, envs, threads, steps):
    ids = deck_ids()
    env = sc.BatchEnv([(ids, NEMESIS_CLASS, ids, NEMESIS_CLASS)] * envs, list(range(1, envs + 1)), threads)
    W = sc.ACTION_SIZE
    o = np.zeros(envs * sc.OBS_V4_SIZE, np.uint8)
    orc = np.zeros(envs * sc.ORACLE_V4_SIZE, np.uint8)
    mask = np.zeros(envs * W, np.uint8)
    rew = np.zeros(envs, np.float32)
    done = np.zeros(envs, np.uint8)
    dp = np.zeros(envs, np.uint8)
    env.reset_rl_v4_into(o, orc, mask, dp)
    finished, t_env, t_nn = 0, 0.0, 0.0
    warmup = 200  # 開始直後は短い試合だけが終わり試合/秒が偏るので、計測前に回しておく
    with torch.inference_mode():
        for k in range(warmup + steps):
            if k == warmup:
                finished, t_env, t_nn = 0, 0.0, 0.0
                t0 = time.perf_counter()
            t1 = time.perf_counter()
            x = torch.from_numpy(o.reshape(envs, -1)).to(device, non_blocking=True).float() / 255
            m = torch.from_numpy(mask.reshape(envs, W)).to(device, non_blocking=True).bool()
            logits = model(x).masked_fill(~m, -1e9)
            act = torch.distributions.Categorical(logits=logits).sample().to("cpu", torch.int64).numpy()
            t2 = time.perf_counter()
            env.step_rl_v4_into(act, o, orc, mask, rew, done, dp)
            t_env += time.perf_counter() - t2
            t_nn += t2 - t1
            finished += int(done.sum())
    dt = time.perf_counter() - t0
    total = envs * steps
    return {"envs": envs, "threads": threads, "steps_per_sec": total / dt,
            "games_per_sec": finished / dt, "env_share": t_env / dt, "nn_share": t_nn / dt,
            "games_per_hour": finished / dt * 3600}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=Path, required=True)
    ap.add_argument("--envs", default="1024,2048,4096")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--steps", type=int, default=300)
    a = ap.parse_args()
    sc.load_bundle(str((a.core / "data" / "bundle.json").resolve()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = make_policy(device)
    out = {"device": str(device),
           "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
           "params": sum(p.numel() for p in model.parameters()),
           "infer_only": [infer_only(model, device, b) for b in (1024, 4096, 16384)],
           "loop": []}
    print(json.dumps(out["infer_only"]), flush=True)
    for e in [int(x) for x in a.envs.split(",")]:
        r = loop(model, device, e, a.threads, a.steps)
        out["loop"].append(r)
        print(json.dumps(r), flush=True)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
