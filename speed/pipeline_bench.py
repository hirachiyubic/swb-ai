"""CPU の対局と GPU の推論を重ねて回し、自己対戦の試合/秒を測る。

    python -B pipeline_bench.py --core /content/swb-core --envs 4096 --threads 12 --steps 300

環境を前半 A と後半 B に分け、A の対局を進めている間に B の推論をする（逆も同じ）。
swb-core の step は GIL を外すので、Python のスレッド1本で重なる。
--mode seq は段階0の gpu_bench.py と同じ逐次ループ（比較用）。
--check は貪欲方策（argmax）で seq と pipe を回し、出力が1バイトも違わないことを確かめる。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import swb_core as sc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage0"))
from stage0_bench import NEMESIS_CLASS, deck_ids  # noqa: E402

W = sc.ACTION_SIZE
OBS = sc.OBS_V4_SIZE
ORC = sc.ORACLE_V4_SIZE


class Policy:
    """V4 観察 → 112 行動の MLP（gpu_bench.py と同じ形）。torch が無ければ NumPy で代用する。"""

    def __init__(self, backend: str, greedy: bool, seed: int = 0):
        self.greedy = greedy
        self.backend = backend
        if backend == "torch":
            import torch
            self.torch = torch
            self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            torch.manual_seed(seed)
            self.net = torch.nn.Sequential(
                torch.nn.Linear(OBS, 1024), torch.nn.ReLU(),
                torch.nn.Linear(1024, 512), torch.nn.ReLU(),
                torch.nn.Linear(512, W),
            ).to(self.dev).eval()
            self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        else:
            r = np.random.default_rng(seed)
            self.ws = [r.standard_normal((a, b), np.float32) / np.sqrt(a) for a, b in ((OBS, 1024), (1024, 512), (512, W))]
            self.rng = np.random.default_rng(seed)

    def __call__(self, obs: np.ndarray, mask: np.ndarray, out: np.ndarray) -> None:
        n = out.shape[0]
        if self.backend == "torch":
            t = self.torch
            with t.inference_mode():
                x = t.from_numpy(obs.reshape(n, OBS)).to(self.dev, non_blocking=True).float().div_(255)
                m = t.from_numpy(mask.reshape(n, W)).to(self.dev, non_blocking=True).bool()
                logits = self.net(x).masked_fill_(~m, -1e9)
                if self.greedy:
                    a = logits.argmax(1)
                else:
                    # Gumbel-max: Categorical と同じ分布で、乱数列は self.gen だけで決まる
                    u = t.rand(logits.shape, device=self.dev, generator=self.gen).clamp_(1e-20, 1.0)
                    a = (logits - t.log(-t.log(u))).argmax(1)
                out[:] = a.to("cpu").numpy()
        else:
            h = obs.reshape(n, OBS).astype(np.float32) / 255
            h = np.maximum(h @ self.ws[0], 0)
            h = np.maximum(h @ self.ws[1], 0)
            logits = h @ self.ws[2]
            logits[mask.reshape(n, W) == 0] = -1e9
            if not self.greedy:
                logits += self.rng.gumbel(size=logits.shape).astype(np.float32)
            np.argmax(logits, axis=1, out=out)


class Rollout:
    def __init__(self, envs: int, threads: int, seed0: int = 1):
        ids = deck_ids()
        self.n = envs
        self.env = sc.BatchEnv([(ids, NEMESIS_CLASS, ids, NEMESIS_CLASS)] * envs, list(range(seed0, seed0 + envs)), threads)
        self.obs = np.zeros(envs * OBS, np.uint8)
        self.orc = np.zeros(envs * ORC, np.uint8)
        self.mask = np.zeros(envs * W, np.uint8)
        self.rew = np.zeros(envs, np.float32)
        self.done = np.zeros(envs, np.uint8)
        self.dp = np.zeros(envs, np.uint8)
        self.act = np.zeros(envs, np.int64)
        self.env.reset_rl_v4_into(self.obs, self.orc, self.mask, self.dp)

    def views(self, a: int, b: int):
        return (self.obs[a * OBS:b * OBS], self.orc[a * ORC:b * ORC], self.mask[a * W:b * W],
                self.rew[a:b], self.done[a:b], self.dp[a:b], self.act[a:b])

    def step(self, a: int, b: int) -> None:
        o, r, m, rw, d, p, act = self.views(a, b)
        self.env.step_rl_v4_into(act, o, r, m, rw, d, p, start=a, end=b)

    def infer(self, policy: Policy, a: int, b: int) -> None:
        o, _, m, *_, act = self.views(a, b)
        policy(o, m, act)

    def digest(self, h) -> None:
        for x in (self.obs, self.orc, self.mask, self.rew, self.done, self.dp):
            h.update(x.tobytes())


def run(mode: str, policy: Policy, envs: int, threads: int, steps: int, warmup: int, record=None) -> dict:
    ro = Rollout(envs, threads)
    n, half = envs, envs // 2
    pool = ThreadPoolExecutor(1)
    finished = 0
    t_env = 0.0
    h = hashlib.sha256() if record else None

    def env_job(a, b):
        t = time.perf_counter()
        ro.step(a, b)
        return time.perf_counter() - t

    if mode == "pipe":
        ro.infer(policy, 0, half)
    for k in range(warmup + steps):
        if k == warmup:
            finished, t_env = 0, 0.0
            t0 = time.perf_counter()
        if mode == "seq":
            ro.infer(policy, 0, n)
            t_env += env_job(0, n)
        else:
            fut = pool.submit(env_job, 0, half)       # A の対局
            ro.infer(policy, half, n)                 # その間に B の推論
            t_env += fut.result()
            fut = pool.submit(env_job, half, n)       # B の対局
            ro.infer(policy, 0, half)                 # その間に A の推論
            t_env += fut.result()
        finished += int(ro.done.sum())
        if h is not None:
            ro.digest(h)
    dt = time.perf_counter() - t0
    pool.shutdown()
    return {"mode": mode, "envs": envs, "threads": ro.env.threads, "steps_per_sec": n * steps / dt,
            "games_per_sec": finished / dt, "games_per_hour": finished / dt * 3600,
            "env_busy": t_env / dt, "episodes": int(sum(ro.env.episodes())),
            "digest": h.hexdigest()[:16] if h is not None else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=Path, required=True)
    ap.add_argument("--envs", default="4096")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--backend", choices=("torch", "numpy"), default="torch")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", type=Path, help="結果 JSON の保存先")
    a = ap.parse_args()
    sc.load_bundle(str((a.core / "data" / "bundle.json").resolve()))
    out = {"swb_core": sc.version(), "backend": a.backend}
    if a.check:
        # 貪欲方策なら行動は観察だけで決まる。seq と pipe の出力が同じなら、重ね合わせで結果は変わらない。
        rows = [run(m, Policy(a.backend, True), 256, a.threads, 400, 0, record=True) for m in ("seq", "pipe")]
        out["check"] = {"seq": rows[0]["digest"], "pipe": rows[1]["digest"], "same": rows[0]["digest"] == rows[1]["digest"]}
        print(json.dumps(out["check"]), flush=True)
        if not out["check"]["same"]:
            raise SystemExit("seq と pipe の出力が一致しない")
    out["loop"] = []
    for e in [int(x) for x in a.envs.split(",")]:
        for m in ("seq", "pipe"):
            r = run(m, Policy(a.backend, False), e, a.threads, a.steps, a.warmup)
            out["loop"].append(r)
            print(json.dumps(r), flush=True)
    text = json.dumps(out, indent=2, ensure_ascii=False)
    print(text)
    if a.out:
        a.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
