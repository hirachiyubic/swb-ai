"""まとめたモデルを固定の最終版v4と対戦させて勝率を測る。

    python -u -I -B eval_model.py --model run/global/g00005.pt --rival code/rival.pt \
        --focus code/focus_nemesis.json --games 2000 --out run/eval.jsonl
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--model", type=Path, required=True)
ap.add_argument("--rival", type=Path, required=True)
ap.add_argument("--focus", type=Path, required=True)
ap.add_argument("--games", type=int, default=2000)
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--out", type=Path, default=None)
x = ap.parse_args()

os.environ.setdefault("OMP_NUM_THREADS", str(x.threads))
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import swb_core as sc
from tokennet import TokenNet, load
from train_token import Tok, duel, make_decks
import random

sc.load_bundle(str(HERE / "bundle.json"))
dev = torch.device("cpu")
focus = json.loads(x.focus.read_text())

# Load model under test
d = torch.load(x.model, map_location="cpu", weights_only=False)
if "net" in d:
    net = load({"arch": "token", "cfg": TokenNet(torch.zeros(0, 0)).cfg, "model": d["net"]})
    head = d.get("head", {})
else:
    net = load(d)
    head = d.get("count", {})
net.to(dev).eval()

# Load rival
rival_ck = torch.load(x.rival, map_location="cpu", weights_only=False)
rival_net = load(rival_ck).to(dev).eval()

a = Tok(net, dev, lambda: torch.no_grad(), 128)
b = Tok(rival_net, dev, lambda: torch.no_grad(), 128)

# make_decks を上書きして相手を100% focus のナイトメアにする
import train_token
_orig_make_decks = train_token.make_decks
def _focus_only_make_decks(rng, kinds=None, file="decks15.json", focus=None):
    d = _orig_make_decks(rng, kinds, file, focus)
    if focus:
        n_uniform = len(d.weights) - len(focus["opponents"])
        d.weights = [0.0] * n_uniform + [1.0 / len(focus["opponents"])] * len(focus["opponents"])
    return d
train_token.make_decks = _focus_only_make_decks

rng = random.Random(int(time.time()))
t0 = time.time()
r = duel(a, b, dev, games=x.games, threads=x.threads, focus=focus)
dt = time.time() - t0

nm = r.get("by_class", {}).get("ナイトメア", [0, 0])
row = {
    "model": x.model.name,
    "samples": head.get("samples", 0),
    "games": head.get("games", 0),
    "win": round(r["win"], 4),
    "se": round(r["se"], 4),
    "vs_nightmare": round(nm[0], 4) if nm[1] > 0 else None,
    "vs_nightmare_n": nm[1],
    "first": round(r["first"], 4),
    "second": round(r["second"], 4),
    "eval_games": r["eval_games"],
    "eval_sec": round(dt),
    "time": time.time(),
}

print(json.dumps(row))
sys.stdout.flush()

if x.out:
    with open(x.out, "a") as f:
        f.write(json.dumps(row) + "\n")
