"""段階8: 同じ手番の「終わり方」を何通りも作り、それぞれを何度も最後まで打って、終わり方の優劣を測る。

    python -B gen_turns.py --core /path/to/swb-core --model start.pt --out run/data [--max-minutes 110]

1. 探索 Bot（2/8＋モデルの価値、ランクマと同じ α）同士の対局から、手番の初めの局面を抜き出す。
2. その手番を方策で SAMPLES 通りに打ち切り、探索 Bot が実際に選んだ終わり方と合わせて、違う終わり方を最大 --siblings 個残す。
3. 終わり方ごとに、見えない札（自分の山札の順番・相手の手札と山札）を混ぜ直しながら --rollouts 回、方策同士で最後まで打つ。
   相手が 1 手番返したあとの局面も 1 つ作り、同じように測る（探索は「相手が返したあと」の局面も採点するため）。
   どの手番の初めにもリーサルを計算し、倒し切れるなら勝ちにする。次の相手の手番で倒される終わり方（脅威の見落とし）は、そのまま低い点になる。

シャード（N = 局面数）: obs uint8 [N,1792]（手番側から見た観察）、mask uint8 [N,112]、value float32 [N]（手番側から見た平均の結果）、
  n（打った回数）、group（同じ手番の局面は同じ番号）、kind（0 = 自分が終えた直後、1 = 相手が返したあと）、
  bot（1 = 探索 Bot が選んだ終わり方）、danger（終えた直後の相手の手番で負けた割合。kind 0 だけ）、turn、opp_class
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import random
import secrets
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import swb_core as sc
import torch

from exit_common import A, OBS, Decks, NetEval, bundle_path, load_model, make_teacher, parse_boost, prepare_net

JST = timezone(timedelta(hours=9))


def roots(args, model, device, decks, out: queue.Queue, stop: threading.Event, tid: int, errors: list) -> None:
    """探索 Bot 同士の対局から（手番の初めの局面, 探索 Bot が終えた局面, 相手クラス）を流す。"""
    rng = random.Random(secrets.randbits(60))
    net = NetEval(sc, model, device)

    def put(x) -> None:
        while not stop.is_set():
            try:
                return out.put(x, timeout=1)
            except queue.Full:
                pass

    while not stop.is_set():
        opp, me = decks.sample(rng), rng.randrange(2)
        a, b = (decks.me, opp) if me == 0 else (opp, decks.me)
        seed = rng.randrange(1 << 60)
        try:
            g = sc.Game(a[0], a[1], b[0], b[1], seed)
            g.reset(seed)
            ts = [make_teacher(sc, args.worlds, args.beam, rng.randrange(1 << 60), net, args.alpha) for _ in range(2)]
            root, key = None, None
            for _ in range(4000):
                p, turn = g.decision_player, g.turn
                if key != (p, turn):
                    if root is not None and p != key[0]:
                        put((root, g.clone_game(), key[0], key[1], opp[1]))
                    root, key = None, (p, turn)
                    if turn >= args.min_turn and rng.random() < args.root_prob:
                        root = g.clone_game()
                acts = g.legal_actions()
                _, term, trunc = g.step(acts[0] if len(acts) == 1 else ts[p].act(g))
                if term or trunc or stop.is_set():
                    break
        except Exception as e:  # 1 局の失敗で全体を止めない
            errors.append(f"対局: {type(e).__name__}: {e}")


class Engine:
    """Rollouts に枠を足しながら、方策で手をまとめて決めて進める。"""

    def __init__(self, args, model, device):
        self.model, self.device = model, device
        self.half = next(model.parameters()).dtype == torch.float16
        self.ro = sc.Rollouts(threads=args.threads, lethal_nodes=args.lethal_nodes)
        cap = args.live + 4096
        self.cap = cap
        self.obs, self.mask = np.zeros(cap * OBS, np.uint8), np.zeros(cap * A, np.uint8)
        self.actions = np.zeros(0, np.int64)
        self.t_net = self.t_env = 0.0

    @torch.no_grad()
    def step(self):
        t0 = time.time()
        n, ended = self.ro.step(self.actions, self.obs, self.mask)
        t1 = time.time()
        if n:
            x = torch.from_numpy(self.obs[:n * OBS].reshape(n, OBS)).to(self.device)
            m = torch.from_numpy(self.mask[:n * A].reshape(n, A)).to(self.device).bool()
            lg = self.model(x.half() if self.half else x.float())[0].float().masked_fill(~m, -1e9)
            u = torch.rand_like(lg).clamp_(1e-9, 1 - 1e-7)
            self.actions = (lg - torch.log(-torch.log(u))).argmax(1).cpu().numpy().astype(np.int64)  # Gumbel で方策どおりに抽選
        else:
            self.actions = np.zeros(0, np.int64)
        self.t_env += t1 - t0
        self.t_net += time.time() - t1
        return ended


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--decks", type=Path, required=True)
    ap.add_argument("--my-deck", default="Nightmare-Champ")
    ap.add_argument("--boost", default="")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--worlds", type=int, default=2)
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--max-minutes", type=float, default=110)
    ap.add_argument("--target-groups", type=int, default=0, help="この数の手番がたまったら止める（0 = 時間だけ）")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--root-threads", type=int, default=0, help="探索 Bot の対局に使うスレッド（0 = CPU の 1/4）")
    ap.add_argument("--live", type=int, default=6144, help="同時に打つ数")
    ap.add_argument("--samples", type=int, default=8, help="1 つの手番を方策で何通り打ち切るか")
    ap.add_argument("--siblings", type=int, default=5, help="残す終わり方の数（探索 Bot のぶんを含む）")
    ap.add_argument("--rollouts", type=int, default=32)
    ap.add_argument("--lethal-nodes", type=int, default=300, help="手番ごとのリーサル計算の予算")
    ap.add_argument("--min-turn", type=int, default=3)
    ap.add_argument("--root-prob", type=float, default=1.0)
    ap.add_argument("--groups-per-shard", type=int, default=50)
    ap.add_argument("--progress-seconds", type=float, default=120)
    args = ap.parse_args()

    sc.load_bundle(bundle_path(args.core))
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() // 2))
    decks = Decks(args.decks, args.my_deck, parse_boost(args.boost), weighting="uniform")
    model = prepare_net(load_model(args.model), device)
    have = sum(int(np.load(f)["n_groups"]) for f in args.out.glob("shard_*.npz") if not f.name.endswith(".tmp.npz"))
    if args.target_groups and have >= args.target_groups:
        print(f"既に {have:,} 手番あるので飛ばします", flush=True)
        return
    q: queue.Queue = queue.Queue(maxsize=64)
    stop, errors = threading.Event(), []
    ths = [threading.Thread(target=roots, args=(args, model, device, decks, q, stop, i, errors), daemon=True)
           for i in range(args.root_threads or max(1, os.cpu_count() // 4))]
    for t in ths:
        t.start()
    eng = Engine(args, model, device)
    rng = random.Random(secrets.randbits(60))
    seeds = lambda n: [rng.randrange(1 << 60) for _ in range(n)]  # noqa: E731
    print(f"[{datetime.now(JST):%m/%d %H:%M}] 開始｜{device}・CPU {args.threads} スレッド｜終わり方 最大 {args.siblings}・それぞれ {args.rollouts} 回｜"
          f"既に {have:,} 手番｜相手: {decks.describe()}", flush=True)

    groups: dict[int, dict] = {}   # 手番ごとの作業中の記録
    leaves: dict[int, dict] = {}   # 測っている局面
    tags: dict[int, tuple] = {}    # tag -> ("sample", gid) / ("reply", gid, viewer) / ("roll", leaf id)
    next_id = 0
    shard, n_shard_groups, k = [], 0, 0
    run_tag = f"{datetime.now(JST):%m%d%H%M%S}{secrets.token_hex(3)}"
    st = {"groups": 0, "games": 0, "lethal": 0, "errors": 0, "skipped": 0, "leaves": 0}

    def new_id() -> int:
        nonlocal next_id
        next_id += 1
        return next_id

    def start_leaf(gid: int, g, kind: int, bot: int, viewer: int) -> None:
        lid, tag = new_id(), new_id()
        leaves[lid] = {"gid": gid, "g_player": g.decision_player, "kind": kind, "bot": bot, "sum": 0.0, "n": 0, "lost_next": 0, "left": args.rollouts,
                       "obs": np.frombuffer(g.observation_v4(), np.uint8).copy(), "mask": np.frombuffer(g.mask(), np.uint8).copy(), "viewer": viewer}
        tags[tag] = ("roll", lid)
        eng.ro.add(g, tag, seeds(args.rollouts), viewer)
        groups[gid]["open"] += 1

    def finish_samples(gid: int) -> None:
        """打ち切った終わり方から、違うものを選んで測り始める。"""
        gr = groups[gid]
        seen, picked = set(), []
        for bot, g in [(1, gr["bot_end"])] + [(0, x) for x in gr["ends"]]:
            key = g.observation_v4()
            if key not in seen and len(picked) < args.siblings:
                seen.add(key)
                picked.append((bot, g))
        gr["ends"] = gr["bot_end"] = None
        if len(picked) < 2:   # 比べる相手がない手番は使わない
            st["skipped"] += 1
            del groups[gid]
            return
        for bot, g in picked:
            start_leaf(gid, g, 0, bot, gr["player"])
            tag = new_id()
            tags[tag] = ("reply", gid, bot)
            eng.ro.add(g, tag, seeds(1), gr["player"], handoff=True)
            gr["open"] += 1

    def close(gid: int) -> None:
        nonlocal shard, n_shard_groups
        gr = groups[gid]
        gr["open"] -= 1
        if gr["open"]:
            return
        for x in gr["rows"]:
            shard.append((x, gr))
        n_shard_groups += 1
        st["groups"] += 1
        del groups[gid]
        if n_shard_groups >= args.groups_per_shard:
            save()

    def save() -> None:
        nonlocal shard, n_shard_groups, k
        if not shard:
            return
        gid = {id(gr): i for i, gr in enumerate({id(gr): gr for _, gr in shard}.values())}
        arr = {"obs": np.stack([x["obs"] for x, _ in shard]), "mask": np.stack([x["mask"] for x, _ in shard]),
               "value": np.array([x["sum"] / x["n"] for x, _ in shard], np.float32), "n": np.array([x["n"] for x, _ in shard], np.uint16),
               "group": np.array([gid[id(gr)] for _, gr in shard], np.int32), "kind": np.array([x["kind"] for x, _ in shard], np.uint8),
               "bot": np.array([x["bot"] for x, _ in shard], np.uint8), "danger": np.array([x["lost_next"] / x["n"] for x, _ in shard], np.float32),
               "turn": np.array([gr["turn"] for _, gr in shard], np.uint8), "opp_class": np.array([gr["opp_class"] for _, gr in shard], np.uint8),
               "n_groups": np.asarray(n_shard_groups)}
        path = args.out / f"shard_{run_tag}_{k:05d}.npz"
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(tmp, **arr)
        os.replace(tmp, path)
        shard, n_shard_groups, k = [], 0, k + 1

    t0 = last = time.time()

    def report() -> None:
        el = time.time() - t0
        print(f"[{datetime.now(JST):%m/%d %H:%M}] {have + st['groups']:,} 手番・{st['leaves']:,} 局面・{st['games']:,} 回打った（{st['games'] / el:.0f} 回/秒、"
              f"うちリーサル判定で決着 {st['lethal'] / max(1, st['games']):.0%}）｜同時 {len(eng.ro):,}・待ち {q.qsize()}｜"
              f"計算の内訳 対局 {eng.t_env / el:.0%}・モデル {eng.t_net / el:.0%}｜失敗 {st['errors'] + len(errors)}", flush=True)

    end = t0 + args.max_minutes * 60
    per_group = args.siblings * args.rollouts * 2
    draining = False
    while True:
        draining = draining or time.time() > end or bool(args.target_groups and have + st["groups"] >= args.target_groups)
        if draining and (not groups or time.time() > end + 180):   # 途中の手番は最後まで測ってから終わる（最大 3 分）
            break
        while not draining and len(eng.ro) + per_group * 2 < args.live:
            try:
                root, bot_end, player, turn, opp_class = q.get(timeout=0.5 if not len(eng.ro) else 0.0005)
            except queue.Empty:
                break
            gid, tag = new_id(), new_id()
            groups[gid] = {"player": player, "turn": min(turn, 255), "opp_class": opp_class, "bot_end": bot_end, "ends": [], "wait": args.samples, "open": 0, "rows": []}
            tags[tag] = ("sample", gid)
            eng.ro.add(root, tag, seeds(args.samples), handoff=True)
        if not len(eng.ro):
            if not draining and not any(t.is_alive() for t in ths):
                raise SystemExit("探索 Bot の対局が全部止まりました: " + "; ".join(errors[-3:]))
            continue
        for tag, winner, turns, lethal, handoff, g in eng.step():
            what = tags[tag]
            if winner == -2:
                st["errors"] += 1
            if what[0] == "sample":
                gr = groups[what[1]]
                gr["wait"] -= 1
                if handoff:
                    gr["ends"].append(g)
                if gr["wait"] == 0:
                    del tags[tag]
                    finish_samples(what[1])
            elif what[0] == "reply":
                del tags[tag]
                if handoff:
                    start_leaf(what[1], g, 1, what[2], groups[what[1]]["player"])
                close(what[1])
            else:
                lf = leaves[what[1]]
                lf["left"] -= 1
                if winner >= -1:
                    r = 0 if winner < 0 else (1 if winner == lf["g_player"] else -1)
                    lf["sum"] += r
                    lf["n"] += 1
                    lf["lost_next"] += lf["kind"] == 0 and r == 1 and turns == 0
                    st["games"] += 1
                    st["lethal"] += lethal
                if lf["left"] == 0:
                    del tags[tag], leaves[what[1]]
                    if lf["n"] >= args.rollouts // 2:
                        groups[lf["gid"]]["rows"].append(lf)
                        st["leaves"] += 1
                    close(lf["gid"])
        if time.time() - last > args.progress_seconds:
            report()
            last = time.time()
    save()
    stop.set()
    report()
    for t in ths:
        t.join(30)
    el = time.time() - t0
    info = {"groups": have + st["groups"], "new": st, "minutes": round(el / 60, 1), "rollouts_per_second": round(st["games"] / el, 1), "error_examples": errors[:3]}
    with open(args.out / "gen_runs.jsonl", "a") as f:
        f.write(json.dumps(info, ensure_ascii=False) + "\n")
    print(f"止めました: {json.dumps(info, ensure_ascii=False)}", flush=True)
    if have + st["groups"] == 0:
        raise SystemExit("1 つも手番がたまりませんでした")


if __name__ == "__main__":
    main()
