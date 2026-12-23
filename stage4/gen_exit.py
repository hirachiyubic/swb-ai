"""段階4: 探索 Bot（Teacher）にネットの評価を組み込んで自己対戦し、「探索が選んだ手と手ごとの評価」を棋譜にする。

    python -B gen_exit.py --core /path/to/swb-core --model policy.pt --out run/iter_001/data \
        [--target-games 20000] [--max-minutes 360] [--threads 12] [--worlds 2 --beam 8] [--alpha 1.0] [--boost '1,4,5,6:2']

- 自分は --my-deck（既定 Nightmare-Champ）に固定、相手は data/opponent_decks.json の 21 デッキ。
  相手の重みは段階3と同じレート重み × --boost のクラス倍率（既定: エルフ・ドラゴン・ナイトメア・ビショップを 2 倍）。
- 両方の席が同じ探索（Teacher worlds×beam ＋ ネットの価値）で打つ。探索の葉の評価は swb-core の NetServer が
  1回の探索ぶん（数百の葉）をまとめ、GPU のネットで一度に計算する。
- 記録するのは合法手が2つ以上で、Teacher が「自明」と判定しなかった局面（--learn mine なら自分のデッキの席だけ）。
- --target-games 局に達するか --max-minutes を過ぎたら止まる。既にある shard_*.npz の局数も数えるので、
  切れても同じコマンドで続きから（作りかけの shard だけ捨てる）。

各シャード（N = 局面数）:
    obs     uint8   [N, 1792]  手番側の公開観察 V4
    mask    uint8   [N, 112]   合法手マスク
    action  uint8   [N]        探索が選んだ手
    q       float16 [N, 112]   探索の手ごとの評価（手番側から見た値、評価していない手は NaN）
    outcome int8    [N]        その局の結果（手番側から見て +1 / −1 / 0）
    turn, seat, mine, opp_class, game
    n_games int     このシャードの局数
"""
from __future__ import annotations

import argparse
import json
import os
import random
import secrets
import socket
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import swb_core as sc
import torch

from exit_common import (A, CLASS_NAMES, Decks, NetEval, bundle_path, load_model, make_teacher, outcome_for, parse_boost,
                         prepare_net)

JST = timezone(timedelta(hours=9))


def jst() -> str:
    return datetime.now(JST).strftime("%m/%d %H:%M")


class ShardCounter:
    """フォルダの shard_*.npz の局数・局面数を数える（読んだシャードは覚えておく）。

    助っ人（別のランタイムの gen_exit.py）も同じフォルダに書くので、途中でも数え直して合計で止まる。
    書きかけ（*.tmp.npz）は数えない。読めないシャードは、30 分以上前のものだけ壊れたとみなして消す
    （Drive の同期中で一時的に読めないものを消さないように）。
    """

    def __init__(self, out: Path):
        self.out = out
        self.seen: dict[str, tuple[int, int]] = {}

    def count(self, exclude_tag: str | None = None) -> tuple[int, int]:
        games = samples = 0
        for f in self.out.glob("shard_*.npz"):
            if f.name.endswith(".tmp.npz") or (exclude_tag and f"_{exclude_tag}_" in f.name):
                continue
            if f.name not in self.seen:
                try:
                    with np.load(f) as z:
                        self.seen[f.name] = (int(z["n_games"]), len(z["action"]))
                except Exception:
                    try:
                        if time.time() - f.stat().st_mtime > 1800:
                            f.unlink(missing_ok=True)
                    except OSError:
                        pass
                    continue
            g, n = self.seen[f.name]
            games += g
            samples += n
        return games, samples


def count_existing(out: Path) -> tuple[int, int]:
    return ShardCounter(out).count()


def play_game(g, teachers, me_seat: int, learn: str, rng: random.Random, explore_turns: int, explore_temp: float, max_steps: int = 4000,
              record_all: bool = False):
    """record_all: 価値の学習用に、合法手が1つだけの局面と「自明」の局面も残す（探索の葉はターンの切り替わりの局面なので、そこを抜かさない）。"""
    rows = []

    def keep(action: int, q) -> None:
        rows.append((np.frombuffer(g.observation_v4(), np.uint8).copy(), np.frombuffer(g.mask(), np.uint8).copy(),
                     action, q, min(g.turn, 255), g.decision_player))

    for _ in range(max_steps):
        acts = g.legal_actions()
        if len(acts) == 1:
            action = acts[0]
            if record_all and (learn == "both" or g.decision_player == me_seat):
                keep(action, np.full(A, np.nan, np.float16))
        else:
            seat = g.decision_player
            info = teachers[seat].analyze(g)
            action = int(info["action"])
            qs = info.get("q") or []
            if explore_turns and g.turn <= explore_turns and len(qs) > 1 and explore_temp > 0:
                a_ids = np.array([a for a, _ in qs])
                v = np.array([x for _, x in qs], np.float64) / explore_temp
                p = np.exp(v - v.max())
                action = int(rng.choices(a_ids.tolist(), (p / p.sum()).tolist())[0])
            if (record_all or not info.get("trivial", False)) and (learn == "both" or seat == me_seat):
                q = np.full(A, np.nan, np.float16)
                for a, x in qs:
                    q[a] = x
                keep(action, q)
        _, term, trunc = g.step(action)
        if term or trunc:
            return rows, (g.winner if term else None), g.turn
    return rows, None, g.turn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True, help="探索に組み込むネット（.pt か .onnx）")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--decks", type=Path, default=Path(__file__).resolve().parent.parent / "data" / "opponent_decks.json")
    ap.add_argument("--my-deck", default="Nightmare-Champ")
    ap.add_argument("--boost", default="1,4,5,6:2", help="相手クラスの倍率（'1,4,5,6:2' = エルフ・ドラゴン・ナイトメア・ビショップを 2 倍、'' で倍率なし）")
    ap.add_argument("--deck-weighting", choices=("rating", "uniform"), default="rating", help="相手デッキの引き方（uniform は段階6と同じ。クラスの倍率は --boost）")
    ap.add_argument("--record-all", type=int, default=0, help="1 = 合法手が1つの局面と自明な局面も残す（価値の学び直し用）")
    ap.add_argument("--deck-temp", type=float, default=200.0)
    ap.add_argument("--learn", choices=("both", "mine"), default="both", help="記録する席（both = 両方 / mine = 自分のデッキだけ）")
    ap.add_argument("--target-games", type=int, default=20000, help="このフォルダの合計局数がここに達したら止める")
    ap.add_argument("--max-minutes", type=float, default=0, help="今回の実行時間の上限（0 = 無制限）")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--worlds", type=int, default=2)
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=1.0, help="探索の葉の評価でのネットの重み（1 = ネットだけ、0 = 手書き評価だけ）")
    ap.add_argument("--prior-k", type=int, default=0, help=">0 なら最初の手を方策の上位 k 手に絞る（速くなるが、方策の誤りも引き継ぐ）")
    ap.add_argument("--leaf-top", type=int, default=0, help=">0 なら手書き評価の上位の葉だけネットに回す（速くなる）")
    ap.add_argument("--explore-turns", type=int, default=0, help="このターンまでは探索の評価から確率的に手を選ぶ（0 = 常に探索の最善手）")
    ap.add_argument("--explore-temp", type=float, default=0.05)
    ap.add_argument("--games-per-shard", type=int, default=25, help="スレッドごとに、この局数ためたら保存")
    ap.add_argument("--progress-seconds", type=float, default=120)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    sc.load_bundle(bundle_path(args.core))
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() // 4))
    decks = Decks(args.decks, args.my_deck, parse_boost(args.boost), args.deck_temp, args.deck_weighting)
    counter = ShardCounter(args.out)
    have_games, have_samples = counter.count()
    if have_games >= args.target_games:
        print(f"{args.out} は既に {have_games:,} 局（目標 {args.target_games:,}）あるので、棋譜づくりは飛ばします。", flush=True)
        return
    model = prepare_net(load_model(args.model), device)
    nets: list[NetEval] = []
    meta = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    meta |= {"device": str(device), "class_share": decks.class_share(), "swb_core": sc.version() if callable(sc.version) else str(sc.version)}
    (args.out / f"meta_{socket.gethostname()}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(f"[{jst()}] 棋譜づくり開始｜モデル {args.model.name}（{device}）｜探索 {args.worlds}/{args.beam}・ネットの重み {args.alpha}｜"
          f"threads={args.threads}｜既に {have_games:,} 局 / 目標 {args.target_games:,} 局", flush=True)
    print(f"自分 {decks.me[3]} {decks.me[2]}｜相手のクラス比率: {decks.describe()}", flush=True)

    t0 = time.time()
    deadline = t0 + args.max_minutes * 60 if args.max_minutes > 0 else None
    # 別のランタイム（助っ人）と同時に書いても名前とシードがぶつからないように、時刻＋乱数
    tag = datetime.now(JST).strftime("%m%d%H%M%S") + secrets.token_hex(3)
    lock = threading.Lock()
    st = {"games": have_games, "samples": have_samples, "others": (have_games, have_samples), "own_samples": 0, "new_games": 0, "turns": 0, "class_games": {}, "errors": 0, "stop": False}

    def save(tid: int, k: int, cols: dict, n_games: int) -> None:
        if not cols["action"]:
            return
        arr = {"obs": np.stack(cols["obs"]), "mask": np.stack(cols["mask"]), "action": np.asarray(cols["action"], np.uint8),
               "q": np.stack(cols["q"]), "outcome": np.asarray(cols["outcome"], np.int8), "turn": np.asarray(cols["turn"], np.uint8),
               "seat": np.asarray(cols["seat"], np.uint8), "mine": np.asarray(cols["mine"], np.uint8),
               "opp_class": np.asarray(cols["opp_class"], np.uint8), "game": np.asarray(cols["game"], np.uint16),
               "n_games": np.asarray(n_games)}
        path = args.out / f"shard_{tag}_{tid:02d}_{k:05d}.npz"
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(tmp, **arr)
        os.replace(tmp, path)

    def worker(tid: int) -> None:
        rng = random.Random(args.seed * 1_000_003 + tid * 7919 + int(tag, 16))
        net = NetEval(sc, model, device)
        with lock:
            nets.append(net)
        # 席ごとに Teacher を分ける（ターン内の読み筋の使い回しが混ざらないように）。NetServer は同時に1つの探索しか使わないので共有できる
        teachers = [make_teacher(sc, args.worlds, args.beam, rng.randrange(1 << 62), net, args.alpha, args.prior_k, args.leaf_top) for _ in range(2)]
        k = 0
        new = lambda: {c: [] for c in ("obs", "mask", "action", "q", "outcome", "turn", "seat", "mine", "opp_class", "game")}  # noqa: E731
        cols, n_games = new(), 0
        while True:
            with lock:
                if st["stop"] or st["games"] >= args.target_games or (deadline and time.time() >= deadline):
                    st["stop"] = True
                    break
            opp = decks.sample(rng)
            me_seat = rng.randrange(2)
            pair = [(decks.me[0], decks.me[1]), (opp[0], opp[1])] if me_seat == 0 else [(opp[0], opp[1]), (decks.me[0], decks.me[1])]
            seed = rng.randrange(1 << 62)
            g = sc.Game(pair[0][0], pair[0][1], pair[1][0], pair[1][1], seed)
            g.reset(seed)
            try:
                rows, winner, turns = play_game(g, teachers, me_seat, args.learn, rng, args.explore_turns, args.explore_temp,
                                              record_all=bool(args.record_all))
            except Exception as e:  # 1局の失敗で全体を止めない
                with lock:
                    st["errors"] += 1
                    if st["errors"] <= 5:
                        print(f"  局の失敗（スレッド {tid}）: {type(e).__name__}: {e}", flush=True)
                    if st["errors"] > 50:
                        st["stop"] = True
                continue
            for obs, mask, action, q, turn, seat in rows:
                cols["obs"].append(obs); cols["mask"].append(mask); cols["action"].append(action); cols["q"].append(q)
                cols["outcome"].append(outcome_for(winner, seat)); cols["turn"].append(turn); cols["seat"].append(seat)
                cols["mine"].append(int(seat == me_seat)); cols["opp_class"].append(opp[1]); cols["game"].append(n_games)
            n_games += 1
            with lock:
                st["new_games"] += 1; st["own_samples"] += len(rows); st["turns"] += turns
                st["games"] = st["others"][0] + st["new_games"]; st["samples"] = st["others"][1] + st["own_samples"]
                cg = st["class_games"].setdefault(opp[1], [0, 0])
                cg[0] += outcome_for(winner, me_seat) == 1
                cg[1] += 1
            if n_games >= args.games_per_shard:
                save(tid, k, cols, n_games)
                k += 1
                cols, n_games = new(), 0
        save(tid, k, cols, n_games)

    def report() -> None:
        el = time.time() - t0
        with lock:
            ng, gs, ss, tt = st["new_games"], st["games"], st["samples"], st["turns"]
        rate = ng / el * 3600 if el > 0 else 0
        left = (args.target_games - gs) / rate * 3600 if rate > 0 else float("nan")
        calls = sum(n.calls for n in nets)
        rows_per_call = sum(n.rows for n in nets) / max(1, calls)
        print(f"[{jst()}] {gs:,} / {args.target_games:,} 局・{ss:,} 局面｜{rate:,.0f} 局/時・平均 {tt / max(1, ng):.1f} ターン｜"
              f"ネット {calls:,} 回（1回 {rows_per_call:.0f} 行）｜残り {left / 3600:.1f} 時間の見込み", flush=True)

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(args.threads)]
    for th in threads:
        th.start()
    last = last_count = time.time()
    while any(th.is_alive() for th in threads):
        time.sleep(1)
        if time.time() - last_count >= 60:  # 助っ人のぶんも数え直す
            others = counter.count(exclude_tag=tag)
            with lock:
                st["others"] = others
                st["games"] = others[0] + st["new_games"]; st["samples"] = others[1] + st["own_samples"]
            last_count = time.time()
        if time.time() - last >= args.progress_seconds:
            report()
            last = time.time()
    report()
    el = time.time() - t0
    by_cls = {CLASS_NAMES.get(c, str(c)): f"{v[1]} 局" for c, v in sorted(st["class_games"].items())}
    print(f"[{jst()}] 止めました（{el / 60:.0f} 分）｜今回 {st['new_games']:,} 局・合計 {st['games']:,} 局・{st['samples']:,} 局面｜"
          f"相手のクラス別: {by_cls}｜失敗 {st['errors']} 局", flush=True)
    stats = {"games": st["games"], "samples": st["samples"], "minutes": round(el / 60, 1), "new_games": st["new_games"],
             "games_per_hour": round(st["new_games"] / max(el, 1) * 3600), "errors": st["errors"]}
    with open(args.out / "gen_runs.jsonl", "a") as f:
        f.write(json.dumps(stats) + "\n")
    if st["errors"] > 50:
        raise SystemExit("局の失敗が多すぎるので止めました")


if __name__ == "__main__":
    main()
