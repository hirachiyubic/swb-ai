"""学習を始める準備：config.json と、はじめのモデル（g000001.bin）を作る。

    python -B init_run.py --root RUN --start start.pt [--set lr=4e-5 goal_samples=2e8 ...]
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True)
ap.add_argument("--start", type=Path, required=True)
ap.add_argument("--critic", default="critic_nm6.pt", help="はじめの価値ネット（code/ の中のファイル名）")
ap.add_argument("--set", nargs="*", default=[])
x = ap.parse_args()
from common import *  # noqa: E402,F403
from share import write_bin, write_json  # noqa: E402

C = {"ver": 1, "league": [], "league_frac": 0.2, "league_decks": 0.25, "mirror_cap": 1.0, "focus": "focus_nightmare6.json", "foes": ["nm6.pt", "v4.pt", "v3.pt", "fc50M.bin"],
     "envs": 512, "horizon": 16, "batch": 2048, "preroll": 60, "past_frac": 0.2, "past_updates": 10, "second_frac": 0.6,
     "lr": 4e-5, "lr_end": 3e-6, "critic_lr": 1e-4, "warmup": 30, "ent": 1e-3, "ent_end": 3e-4, "clip": 0.2, "keep": 0.4, "value_only": 0.2, "gamma": 1.0,
     "outer": 1.0, "critic_samples": 5e6, "goal_samples": 1.5e8, "round_sec": 90, "ema_samples": 1e7, "pool_samples": 1e7, "step_samples": 1e7}


def first_critic():
    """前の学習が終わったときの価値ネットから始める（teacher.bin のものより、いまの方策に合っている）。"""
    c = Critic()
    c.load_state_dict(torch.load(x.critic if Path(x.critic).is_absolute() else HERE / x.critic))
    return c


for kv in x.set:
    k, v = kv.split("=", 1)
    assert k in C, k
    C[k] = json.loads(v)
if (x.root / "config.json").exists():
    raise SystemExit("もう始まっています。別のフォルダにしてください")
net, critic = net_of(x.start), first_critic()
write_json(x.root / "config.json", C)
(x.root / "work").mkdir(exist_ok=True)
write_bin(x.root / "global" / "g000001.bin", pack(net, critic), False, samples=0, games=0, used={}, seen={}, done=False)
print(json.dumps(C, indent=1))
