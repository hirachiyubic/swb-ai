"""段階2: swb-core 付属の探索 Bot（Teacher）同士の対戦で BC 用の棋譜を作る。
自分側は常にネメシス40枚。--opponents を付けると相手を全クラスのデッキに回す（付けなければネメシスミラー）。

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
    opp_class uint8 [N]        相手のクラス（--opponents を使ったとき。1=エルフ … 7=ネメシス）
合法手が1つしかない局面と、Teacher が「自明」と判定した局面は記録しない。
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue
import time
from datetime import datetime, timedelta, timezone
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


JST = timezone(timedelta(hours=9))


def jst(ts: float, seconds: bool = False) -> str:
    return datetime.fromtimestamp(ts, JST).strftime("%H:%M:%S" if seconds else "%m/%d %H:%M")


def hm(sec: float) -> str:
    sec = max(0, int(sec))
    return f"{sec // 3600}時間{sec % 3600 // 60:02d}分" if sec >= 3600 else f"{sec // 60}分"


def deck_ids() -> list[int]:
    return [cid for cid, n in sorted(NEMESIS_DECK.items()) for _ in range(n)]


def play_game(seed: int, teachers, opp=None, me_seat: int = 0, max_steps: int = 3000):
    """1局打って、記録した局面の列と勝者を返す。

    opp = (card_ids, class_id) のときは自分（ネメシス40枚）が me_seat に座り、相手デッキはもう一方の席。
    記録するのはネメシス側の手番だけ（相手もネメシスなら両方）。opp=None はネメシスミラー。
    """
    ids = deck_ids()
    if opp is None:
        decks = [(ids, NEMESIS_CLASS), (ids, NEMESIS_CLASS)]
        record = {0, 1}
    else:
        decks = [None, None]
        decks[me_seat] = (ids, NEMESIS_CLASS)
        decks[1 - me_seat] = opp
        record = {me_seat} | ({1 - me_seat} if sorted(opp[0]) == ids else set())
    g = sc.Game(decks[0][0], decks[0][1], decks[1][0], decks[1][1], seed)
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
            if seat in record and not info.get("trivial", False):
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


def make_shard(args_tuple, progress=None) -> dict:
    shard, out, games, worlds, beam, base_seed, core, opponents = args_tuple
    path = Path(out) / f"shard_{shard:05d}.npz"
    if path.exists():
        return {"shard": shard, "skipped": True}
    sc.load_bundle(str(Path(core) / "data" / "bundle.json"))
    seed0 = base_seed * 1_000_003 + shard * games
    teachers = [sc.Teacher(worlds=worlds, beam=beam, seed=seed0 + 1), sc.Teacher(worlds=worlds, beam=beam, seed=seed0 + 2)]
    cols = {k: [] for k in ("obs", "mask", "action", "q", "outcome", "turn", "seat", "game", "opp_class")}
    wins = [0, 0, 0]
    t0 = time.perf_counter()
    for gi in range(games):
        if opponents:
            d = opponents[(shard * games + gi) % len(opponents)]
            opp, me_seat, opp_class = (d["card_ids"], d["class_id"]), gi % 2, d["class_id"]
        else:
            opp, me_seat, opp_class = None, 0, NEMESIS_CLASS
        rows, winner = play_game(seed0 + gi, teachers, opp, me_seat)
        wins[2 if winner is None else winner] += 1
        if progress is not None:
            progress.put((shard, gi + 1, len(rows)))
        for obs, mask, action, q, turn, seat in rows:
            cols["obs"].append(obs)
            cols["mask"].append(mask)
            cols["action"].append(action)
            cols["q"].append(q)
            cols["outcome"].append(0 if winner is None else (1 if winner == seat else -1))
            cols["turn"].append(min(turn, 255))
            cols["seat"].append(seat)
            cols["game"].append(gi)
            cols["opp_class"].append(opp_class)
    arrays = {
        "obs": np.stack(cols["obs"]).astype(np.uint8),
        "mask": np.stack(cols["mask"]).astype(np.uint8),
        "action": np.asarray(cols["action"], np.uint8),
        "q": np.stack(cols["q"]).astype(np.float16),
        "outcome": np.asarray(cols["outcome"], np.int8),
        "turn": np.asarray(cols["turn"], np.uint8),
        "seat": np.asarray(cols["seat"], np.uint8),
        "game": np.asarray(cols["game"], np.uint16),
        "opp_class": np.asarray(cols["opp_class"], np.uint8),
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
    ap.add_argument("--opponents", type=Path, help="相手デッキ一覧（data/opponent_decks.json）。省略時はネメシスミラーだけ")
    ap.add_argument("--budget-file", type=Path, help="--max-minutes を複数回の実行で通算する記録ファイル（切れて再実行しても合計で止まる）")
    ap.add_argument("--progress-seconds", type=float, default=60, help="進み具合を表示する間隔（秒）")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meta = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    meta["swb_core"] = sc.version() if callable(getattr(sc, "version", None)) else str(getattr(sc, "version", ""))
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1))

    todo = [s for s in range(args.shards) if not (args.out / f"shard_{s:05d}.npz").exists()]
    have = args.shards - len(todo)
    total_games = len(todo) * args.games_per_shard
    print(f"作成済み {have} / {args.shards} シャード、これから {len(todo)} シャード（{total_games:,} 局）、workers={args.workers}", flush=True)
    print(f"進み具合を {args.progress_seconds} 秒ごとに表示します。止めても作成済みのシャードは残り、作りかけのシャードだけやり直しになります。", flush=True)
    used_before = 0.0
    if args.budget_file and args.budget_file.exists():
        used_before = json.loads(args.budget_file.read_text())["minutes"]
    deadline = time.time() + (args.max_minutes - used_before) * 60 if args.max_minutes > 0 else None
    if args.budget_file:
        print(f"通算の棋譜づくり時間: これまで {hm(used_before * 60)} / 上限 {hm(args.max_minutes * 60)}", flush=True)
        if deadline is not None and deadline <= time.time():
            print("上限に達しているので、棋譜づくりは飛ばします。", flush=True)
            return

    def save_budget() -> None:
        if args.budget_file:
            tmp = args.budget_file.with_suffix(".tmp")
            tmp.write_text(json.dumps({"minutes": used_before + (time.time() - t0) / 60}))
            os.replace(tmp, args.budget_file)
    opponents = json.loads(args.opponents.read_text(encoding="utf-8"))["decks"] if args.opponents else None
    if opponents:
        print(f"相手デッキ {len(opponents)} 種（{len({d['class_id'] for d in opponents})} クラス）を順番に当てます。自分は常にネメシス40枚、先後は1局ごとに交代", flush=True)
    jobs = [(s, str(args.out), args.games_per_shard, args.worlds, args.beam, args.seed, str(args.core), opponents) for s in todo]
    done = samples = 0
    games_done = {}    # シャード -> 終わった局数（作りかけを含む）
    samples_live = {}  # シャード -> 作りかけの局面数
    t0 = time.time()
    last_print = t0
    stopped_by_deadline = False

    def report(final: bool = False) -> None:
        g = sum(games_done.values())
        el = time.time() - t0
        rate = g / el if el > 0 else 0
        remain = (total_games - g) / rate if rate > 0 else float("nan")
        live = samples + sum(samples_live.values())
        eta = "" if rate == 0 or final else f"｜全部作るまで約 {hm(remain)}（日本時間 {jst(time.time() + remain)} ごろ）"
        if deadline is not None and not final:
            eta += f"｜時間の上限まで {hm(deadline - time.time())}（{jst(deadline)}）"
        head = "終了" if final else "進み具合"
        print(f"[{head}] {jst(time.time(), True)} 経過 {hm(el)}｜シャード {have + done}/{args.shards}｜"
              f"局 {g:,}/{total_games:,}（{100 * g / max(1, total_games):.1f}%）｜局面 {live:,}｜{rate * 3600:.0f} 局/時{eta}", flush=True)

    with mp.get_context("spawn").Manager() as manager:
        progress = manager.Queue()
        with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=4) as pool:
            pending = iter(jobs)
            running = []
            while True:
                while len(running) < args.workers:
                    if deadline is not None and time.time() >= deadline:
                        stopped_by_deadline = True
                        break
                    job = next(pending, None)
                    if job is None:
                        break
                    running.append(pool.apply_async(make_shard, (job, progress)))
                if not running:
                    break
                # 進捗を受け取りながら、終わったシャードを回収する
                try:
                    while True:
                        shard, g, n = progress.get(timeout=1.0)
                        games_done[shard] = g
                        samples_live[shard] = samples_live.get(shard, 0) + n
                except queue.Empty:
                    pass
                for r in [r for r in running if r.ready()]:
                    running.remove(r)
                    res = r.get()
                    if not res.get("skipped"):
                        done += 1
                        samples += res["samples"]
                        samples_live.pop(res["shard"], None)
                        games_done[res["shard"]] = res["games"]
                        print(f"シャード {res['shard']} 完成: {res['games']} 局、{res['samples']:,} 局面、{hm(res['seconds'])}（Drive に保存済み）", flush=True)
                if time.time() - last_print >= args.progress_seconds:
                    report()
                    save_budget()
                    last_print = time.time()
    report(final=True)
    save_budget()
    if stopped_by_deadline:
        if args.budget_file:
            print(f"通算の上限（{hm(args.max_minutes * 60)}）に達したので棋譜づくりを終えます。上限を増やして実行すれば追加で作ります。", flush=True)
        else:
            print(f"--max-minutes（{args.max_minutes:g} 分）に達したので新しいシャードを始めずに止めました。同じセルを実行し直すと続きから作ります。", flush=True)
    hours = (time.time() - t0) / 3600
    print(json.dumps({"new_shards": done, "new_samples": samples, "hours": round(hours, 3),
                      "samples_per_hour": round(samples / hours) if hours > 0 else None}), flush=True)


if __name__ == "__main__":
    main()
