"""swb-core で Bot 同士を対戦させる評価ハーネス（段階1）。

    python -B selfplay/harness.py --core /path/to/swb-core --games 100 \
        --bot-a "dotnet csharp/src/SwbAi.Cli/bin/Release/net8.0/swbai.dll stdio --bot rule" \
        --bot-b random

Bot の指定は random（Python 内のランダム）、teacher[:worlds[:beam]]（swb-core 付属の探索 Bot）、policy:<bc_policy.onnx か best.pt>（段階2の方策）、
または標準入出力で話すコマンド。
コマンド側の Bot には1行1JSONで
    {"type":"decide","seat":s,"view":<swb_core.live_view>,"options":[<swb_core.describe_action>...]}
を送り、{"index":k} を受け取る。デッキは両者ともネメシス40枚（Nemesis-Champ と同じ）。
各ペアは先後を入れ替えて2局ずつ打つ。結果は JSON で標準出力へ。
"""
from __future__ import annotations

import argparse
import json
import random
import shlex
import subprocess
import sys
import time
from pathlib import Path

import swb_core as sc

NEMESIS_DECK = {
    10503210: 3, 10573310: 3, 10574120: 3, 10874110: 2, 10874120: 3,
    10974120: 2, 11002110: 1, 11003210: 3, 11071110: 3, 11072110: 3,
    11072310: 2, 11073110: 3, 11073310: 3, 11074110: 3, 11074120: 3,
}
NEMESIS_CLASS = 7


def deck_ids() -> list[int]:
    ids = [cid for cid, n in sorted(NEMESIS_DECK.items()) for _ in range(n)]
    assert len(ids) == 40
    return ids


class RandomBot:
    name = "random"

    def __init__(self, seed: int):
        self.rng = random.Random(seed)

    def decide(self, game, seat: int, actions: list[int]) -> int:
        return self.rng.randrange(len(actions))

    def close(self) -> None:
        pass


class ProcessBot:
    def __init__(self, command: str):
        self.name = command
        self.proc = subprocess.Popen(
            shlex.split(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1
        )
        self.latency: list[float] = []

    def decide(self, game, seat: int, actions: list[int]) -> int:
        view = json.loads(sc.live_view(game, seat, 0))
        options = [json.loads(sc.describe_action(game, a)) for a in actions]
        msg = {"type": "decide", "seat": seat, "view": view, "options": options}
        t0 = time.perf_counter()
        self.proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        self.latency.append(time.perf_counter() - t0)
        if not line:
            raise RuntimeError(f"bot exited: {self.name}")
        k = int(json.loads(line)["index"])
        if not 0 <= k < len(actions):
            raise RuntimeError(f"bot returned out-of-range index {k}")
        return k

    def close(self) -> None:
        try:
            self.proc.stdin.write(json.dumps({"type": "shutdown"}) + "\n")
            self.proc.stdin.flush()
        except OSError:
            pass
        self.proc.wait(timeout=10)


class TeacherBot:
    """swb-core 付属の探索 Bot（公開情報のみ、相手手札はクラスの候補から推定）。spec は teacher[:worlds[:beam]]。"""

    def __init__(self, spec: str, seed: int):
        parts = spec.split(":")
        worlds = int(parts[1]) if len(parts) > 1 else 6
        beam = int(parts[2]) if len(parts) > 2 else 24
        self.name = spec
        self.t = sc.Teacher(worlds=worlds, beam=beam, seed=seed)
        self.latency: list[float] = []

    def decide(self, game, seat: int, actions: list[int]) -> int:
        t0 = time.perf_counter()
        a = self.t.act(game)
        self.latency.append(time.perf_counter() - t0)
        return actions.index(a)

    def close(self) -> None:
        pass


class PolicyBot:
    """段階2の BC 方策（bc_policy.onnx か best.pt）。合法手の中でロジット最大の手を選ぶ。spec は policy:<path>。"""

    def __init__(self, spec: str):
        import numpy as np
        self.np = np
        path = spec.split(":", 1)[1]
        self.name = spec
        if path.endswith(".onnx"):
            import onnxruntime as ort
            sess = ort.InferenceSession(path)
            self.f = lambda x: sess.run(["logits"], {"obs": x})[0][0]
        else:
            import torch
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "stage2"))
            from train_bc import BCNet
            ck = torch.load(path, map_location="cpu")
            net = BCNet(ck["args"]["hidden"], ck["args"]["hidden2"]).eval()
            net.load_state_dict(ck["model"])
            self.f = lambda x: net(torch.from_numpy(x))[0][0].detach().numpy()
        self.latency: list[float] = []

    def decide(self, game, seat: int, actions: list[int]) -> int:
        t0 = time.perf_counter()
        x = self.np.frombuffer(game.observation_v4(), self.np.uint8).astype(self.np.float32)[None]
        lg = self.f(x)
        k = max(range(len(actions)), key=lambda i: lg[actions[i]])
        self.latency.append(time.perf_counter() - t0)
        return k

    def close(self) -> None:
        pass


def make_bot(spec: str, seed: int):
    if spec.startswith("policy:"):
        return PolicyBot(spec)
    if spec == "random":
        return RandomBot(seed)
    if spec.startswith("teacher"):
        return TeacherBot(spec, seed)
    return ProcessBot(spec)


def play(bots: list, seed: int, max_steps: int, decks=None) -> dict:
    """bots[0] が seat 0（先攻）。decks は席ごとの (card_ids, class_id)（省略時はネメシスミラー）。"""
    ids = deck_ids()
    decks = decks or [(ids, NEMESIS_CLASS), (ids, NEMESIS_CLASS)]
    g = sc.Game(decks[0][0], decks[0][1], decks[1][0], decks[1][1], seed)
    g.reset(seed)
    steps = 0
    while steps < max_steps:
        acts = g.legal_actions()
        seat = g.decision_player
        k = bots[seat].decide(g, seat, acts)
        _, term, trunc = g.step(acts[k])
        steps += 1
        if term or trunc:
            return {"winner": g.winner, "turns": g.turn, "steps": steps, "truncated": bool(trunc)}
    return {"winner": None, "turns": g.turn, "steps": steps, "truncated": True}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=Path, required=True, help="swb-core リポジトリ（data/bundle.json がある）")
    ap.add_argument("--bot-a", required=True)
    ap.add_argument("--bot-b", default="random")
    ap.add_argument("--games", type=int, default=50, help="ペア数（先後入れ替えで2倍の局数）")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--decks", type=Path, help="bot-b に持たせるデッキ一覧（data/opponent_decks.json）。bot-a は既定でネメシス")
    ap.add_argument("--deck-a", type=int, help="bot-a に --decks の何番目のデッキを持たせるか（省略でネメシス）")
    args = ap.parse_args()

    sc.load_bundle(str(args.core / "data" / "bundle.json"))
    a, b = make_bot(args.bot_a, args.seed), make_bot(args.bot_b, args.seed + 1)
    wins_a = wins_b = other = 0
    a_first = a_second = 0
    turns = []
    by_class: dict[str, list[int]] = {}
    opp_decks = json.loads(args.decks.read_text(encoding="utf-8"))["decks"] if args.decks else None
    t0 = time.perf_counter()
    try:
        for i in range(args.games):
            seed = args.seed * 100_003 + i
            for a_seat in (0, 1):
                bots = [a, b] if a_seat == 0 else [b, a]
                decks = None
                if opp_decks:
                    d = opp_decks[i % len(opp_decks)]
                    mine = (deck_ids(), NEMESIS_CLASS)
                    if args.deck_a is not None:
                        mine = (opp_decks[args.deck_a]["card_ids"], opp_decks[args.deck_a]["class_id"])
                    pair = [mine, (d["card_ids"], d["class_id"])]
                    decks = pair if a_seat == 0 else pair[::-1]
                r = play(bots, seed, args.max_steps, decks)
                if opp_decks:
                    pc = by_class.setdefault(d.get("class_name", str(d["class_id"])), [0, 0])
                    pc[0] += int(r["winner"] == a_seat)
                    pc[1] += 1
                turns.append(r["turns"])
                if r["winner"] == a_seat:
                    wins_a += 1
                    a_first += a_seat == 0
                    a_second += a_seat == 1
                elif r["winner"] == 1 - a_seat:
                    wins_b += 1
                else:
                    other += 1
    finally:
        a.close()
        b.close()
    n = wins_a + wins_b + other
    out = {
        "bot_a": args.bot_a,
        "bot_b": args.bot_b,
        "games": n,
        "a_wins": wins_a,
        "b_wins": wins_b,
        "no_result": other,
        "a_win_rate": wins_a / n if n else None,
        "a_wins_as_first": a_first,
        "a_wins_as_second": a_second,
        "mean_turns": sum(turns) / len(turns) if turns else None,
        "seconds": time.perf_counter() - t0,
    }
    if by_class:
        out["a_win_rate_by_class"] = {k: round(v[0] / v[1], 3) for k, v in by_class.items()}
    for name, bot in (("a", a), ("b", b)):
        if isinstance(bot, (ProcessBot, TeacherBot, PolicyBot)) and bot.latency:
            lat = sorted(bot.latency)
            out[f"{name}_latency_ms_p50"] = lat[len(lat) // 2] * 1000
            out[f"{name}_latency_ms_max"] = lat[-1] * 1000
    json.dump(out, sys.stdout, ensure_ascii=False, indent=2)
    print()


if __name__ == "__main__":
    main()
