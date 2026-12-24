"""探索 Bot の設定どうしを、C# の Bot と同じネイティブライブラリ（swb_ffi）で直接戦わせる。

    # 16/64 と 32/128 の直接対決（先後を入れ替えた 2 局 × 20 組、相手デッキは 21 種から順に）
    python -B selfplay/search_duel.py duel --a 32/128 --b 16/64 --model ppo.onnx --alpha 0.5 --pairs 20 --workers 4

    # 速さとメモリ（同じ設定どうしで 2 局、1 手ごとの時間と、プロセスのメモリのピーク）
    python -B selfplay/search_duel.py bench --a 32/128 --model ppo.onnx --alpha 0.5 --games 2

    # 局面を小さく持つ探索が、元の探索と同じ手を選ぶことの確認（手書き評価で完全一致を見る）
    python -B selfplay/search_duel.py equiv --a 6/24 --games 4

設定は「世界数/ビーム幅」に、`,名前=値` で swb_teacher_set_param の設定を足せる
（例: 32/128,node_cap=80000 や 16/64,extra_plies=2 や 16/64,compact=0）。

duel は相手デッキ（data/opponent_decks.json の 21 種）1 つにつき 4 局。席 0 が Nightmare-Champ の 40 枚、席 1 が相手デッキで、
先後と「A がどちらのデッキを持つか」を入れ替える。どちらの Bot も相手の登録デッキを知っている（AiRENA と同じ）。
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OBS = 1792

NIGHTMARE = {
    10052110: 2, 10651120: 1, 10751120: 2, 10752110: 3, 10753310: 3, 10754110: 3, 10754120: 3, 10803310: 1,
    10854110: 1, 10854120: 2, 10951120: 3, 10952110: 3, 10954110: 3, 10954120: 3, 11002110: 2, 11054110: 2,
    11054120: 3,
}
NIGHTMARE_CLASS = 5

VALFN = C.CFUNCTYPE(C.c_int, C.c_void_p, C.POINTER(C.c_ubyte), C.c_int, C.POINTER(C.c_float))


def load_lib(path: str | None):
    p = path or os.environ.get("SWB_FFI") or str(ROOT / "native/swb_ffi/target/release/libswb_ffi.so")
    if not Path(p).exists():
        p = str(ROOT / "native/bin/linux-x64/libswb_ffi.so")
    lib = C.CDLL(p)
    lib.swb_load_bundle.argtypes = [C.c_char_p]
    lib.swb_last_error.restype = C.c_void_p
    lib.swb_free_string.argtypes = [C.c_void_p]
    lib.swb_teacher_new.restype = C.c_void_p
    lib.swb_teacher_new.argtypes = [C.c_int, C.c_int, C.c_uint64]
    lib.swb_teacher_free.argtypes = [C.c_void_p]
    lib.swb_teacher_set_pool.argtypes = [C.c_void_p, C.c_int64, C.POINTER(C.c_int64), C.c_int]
    lib.swb_teacher_set_param.argtypes = [C.c_void_p, C.c_char_p, C.c_float]
    lib.swb_teacher_set_value_fn.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_float]
    lib.swb_teacher_act.argtypes = [C.c_void_p, C.c_void_p]
    lib.swb_teacher_stats.argtypes = [C.c_void_p, C.POINTER(C.c_uint64), C.c_int]
    lib.swb_game_new.restype = C.c_void_p
    lib.swb_game_new.argtypes = [C.POINTER(C.c_int64), C.c_int64, C.POINTER(C.c_int64), C.c_int64, C.c_uint64, C.c_int64]
    lib.swb_env_free.argtypes = [C.c_void_p]
    lib.swb_env_step.argtypes = [C.c_void_p, C.c_int]
    lib.swb_env_status.argtypes = [C.c_void_p]
    lib.swb_env_turn.restype = C.c_int64
    lib.swb_env_turn.argtypes = [C.c_void_p]
    if lib.swb_load_bundle(os.environ.get("SWB_BUNDLE", str(ROOT / "data/swb_bundle.json")).encode()) != 0:
        raise RuntimeError("bundle: " + last_error(lib))
    return lib


def last_error(lib) -> str:
    p = lib.swb_last_error()
    s = C.string_at(p).decode("utf-8", "replace") if p else ""
    lib.swb_free_string(p)
    return s


def ids(arr):
    return (C.c_int64 * len(arr))(*arr)


def expand(deck: dict[int, int]) -> list[int]:
    return [k for k in sorted(deck) for _ in range(deck[k])]


class Model:
    """ONNX の価値出力をコールバックにする（C# の PolicyModel.Values と同じ: 入力 obs[n,1792]、出力 value[n]）。"""

    def __init__(self, path: str, threads: int):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.calls = 0
        self.rows = 0
        self.seconds = 0.0

        def cb(_ctx, obs, n, out):
            try:
                t = time.perf_counter()
                x = np.ctypeslib.as_array(obs, shape=(n, OBS)).astype(np.float32)
                v = np.ascontiguousarray(self.sess.run(["value"], {"obs": x})[0], dtype=np.float32).reshape(-1)
                C.memmove(out, v.ctypes.data, 4 * n)
                self.calls += 1
                self.rows += n
                self.seconds += time.perf_counter() - t
                return 0
            except Exception as e:  # noqa: BLE001
                print("value callback:", e, file=sys.stderr)
                return 1

        self.fn = VALFN(cb)


def parse_cfg(s: str):
    head, *rest = s.split(",")
    w, b = head.split("/")
    params = {}
    for kv in rest:
        k, v = kv.split("=")
        params[k] = float(v)
    return int(w), int(b), params


_OPP_MODEL = None


class Bot:
    def __init__(self, lib, cfg: str, seed: int, model: Model | None, alpha: float, opp_class: int, opp_deck: list[int]):
        self.lib = lib
        w, b, params = parse_cfg(cfg)
        alpha = params.pop("alpha", alpha)
        use_opp = params.pop("oppmodel", 0)
        # oppclass=6 なら、相手のクラスがその番号のときだけ相手用モデルを使う
        only = params.pop("oppclass", 0)
        if only and int(only) != opp_class:
            use_opp = 0
        self.t = lib.swb_teacher_new(w, b, seed)
        if not self.t:
            raise RuntimeError(last_error(lib))
        for k, v in params.items():
            if lib.swb_teacher_set_param(self.t, k.encode(), v) != 0:
                raise RuntimeError(f"{k}: {last_error(lib)}")
        if lib.swb_teacher_set_pool(self.t, opp_class, ids(opp_deck), len(opp_deck)) != 0:
            raise RuntimeError(last_error(lib))
        if model is not None:
            if lib.swb_teacher_set_value_fn(self.t, C.cast(model.fn, C.c_void_p), None, alpha) != 0:
                raise RuntimeError(last_error(lib))
            if use_opp:
                # 設定に oppmodel=1 があれば、相手視点の局面だけ SWB_OPP_MODEL の ONNX で採点する
                global _OPP_MODEL
                if _OPP_MODEL is None:
                    _OPP_MODEL = Model(os.environ["SWB_OPP_MODEL"], 1)
                lib.swb_teacher_set_opp_value_fn.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p]
                if lib.swb_teacher_set_opp_value_fn(self.t, C.cast(_OPP_MODEL.fn, C.c_void_p), None) != 0:
                    raise RuntimeError(last_error(lib))
        self.times: list[float] = []
        self.stats: list[list[int]] = []

    def act(self, env) -> int:
        t = time.perf_counter()
        a = self.lib.swb_teacher_act(self.t, env)
        self.times.append(time.perf_counter() - t)
        if a < 0:
            raise RuntimeError("act: " + last_error(self.lib))
        buf = (C.c_uint64 * 12)()
        self.lib.swb_teacher_stats(self.t, buf, 12)
        self.stats.append(list(buf))
        return a

    def close(self):
        self.lib.swb_teacher_free(self.t)


def play(lib, cfgs, decks, classes, seed, first, model, alpha, check=None, max_moves=0):
    """1 局。cfgs[i]・decks[i] は席 i。勝った席（引き分けは None）と両者の Bot を返す。"""
    env = lib.swb_game_new(ids(decks[0]), classes[0], ids(decks[1]), classes[1], seed, first)
    if not env:
        raise RuntimeError("game: " + last_error(lib))
    bots = [Bot(lib, cfgs[i], seed * 2 + i + 1, model, alpha, classes[1 - i], decks[1 - i]) for i in range(2)]
    twins = [Bot(lib, check[i], seed * 2 + i + 1, model, alpha, classes[1 - i], decks[1 - i]) for i in range(2)] if check else None
    diffs = 0
    moves = 0
    winner = None
    while True:
        st = lib.swb_env_status(env)
        if st < 0:
            raise RuntimeError(last_error(lib))
        if st >= 2:
            winner = {2: 0, 3: 1}.get(st)
            break
        a = bots[st].act(env)
        if twins:
            b = twins[st].act(env)
            if a != b:
                diffs += 1
                print(f"  違う手: seed={seed} turn={lib.swb_env_turn(env)} {cfgs[st]}={a} {check[st]}={b}", flush=True)
        if lib.swb_env_step(env, a) != 0:
            raise RuntimeError("step: " + last_error(lib))
        moves += 1
        if max_moves and moves >= max_moves:
            break
    turns = lib.swb_env_turn(env)
    lib.swb_env_free(env)
    return winner, bots, twins, diffs, turns


def peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def opponent_decks():
    return json.loads((ROOT / "data/opponent_decks.json").read_text(encoding="utf-8"))["decks"]


def summarize(times):
    t = np.array(times) if times else np.zeros(1)
    return f"手数 {len(times)}、平均 {t.mean():.2f}秒、中央値 {np.median(t):.2f}秒、95% {np.percentile(t, 95):.2f}秒、最大 {t.max():.2f}秒"


def cmd_bench(args):
    lib = load_lib(args.lib)
    model = Model(args.model, args.onnx_threads) if args.model else None
    opp = opponent_decks()
    mine = expand(NIGHTMARE)
    times, stats = [], []
    t0 = time.time()
    for g in range(args.games):
        o = opp[(args.first_deck + g) % len(opp)]
        _, bots, _, _, turns = play(
            lib, [args.a, args.a], [mine, o["card_ids"]], [NIGHTMARE_CLASS, o["class_id"]], args.seed + g, g % 2, model, args.alpha,
            max_moves=args.max_moves,
        )
        for b in bots:
            times += b.times
            stats += b.stats
            b.close()
        print(f"  {g + 1}局目 対{o['class_name']} {turns}ターン 経過 {time.time() - t0:.0f}秒 ピーク {peak_mb():.0f}MB", flush=True)
    s = np.array(stats, dtype=np.float64)
    out = {
        "cfg": args.a,
        "moves": len(times),
        "mean_s": float(np.mean(times)),
        "median_s": float(np.median(times)),
        "p95_s": float(np.percentile(times, 95)),
        "max_s": float(np.max(times)),
        "peak_mb": peak_mb(),
        "max_leaves": int(s[:, 0].max()),
        "mean_leaves": float(s[:, 0].mean()),
        "capped_moves": int((s[:, 2] > 0).sum()),
        "searched_moves": int((s[:, 3] > 0).sum()),
    }
    if model:
        out |= {"value_rows": model.rows, "value_calls": model.calls, "value_seconds": model.seconds,
                "cache_asked": int(s[-1, 4]) if len(s) else 0}
    print(f"{args.a}: {summarize(times)}、メモリのピーク {peak_mb():.0f}MB")
    print(json.dumps(out, ensure_ascii=False))


def cmd_equiv(args):
    lib = load_lib(args.lib)
    model = Model(args.model, args.onnx_threads) if args.model else None
    opp = opponent_decks()
    mine = expand(NIGHTMARE)
    other = args.b or (args.a + ",compact=0,world_chunk=0")
    total = diffs = 0
    for g in range(args.games):
        o = opp[(args.first_deck + g * 5) % len(opp)]
        _, bots, twins, d, turns = play(
            lib, [args.a, args.a], [mine, o["card_ids"]], [NIGHTMARE_CLASS, o["class_id"]], args.seed + g, g % 2, model, args.alpha,
            check=[other, other],
        )
        n = sum(len(b.times) for b in bots)
        ta = sum(sum(b.times) for b in bots)
        tb = sum(sum(b.times) for b in twins)
        total += n
        diffs += d
        for b in bots + twins:
            b.close()
        print(f"  {g + 1}局目 対{o['class_name']} {turns}ターン {n}手 違い {d}  {args.a}: {ta:.1f}秒  {other}: {tb:.1f}秒", flush=True)
    print(f"{total}手のうち違う手 {diffs}（{args.a} と {other}）")
    return diffs


def duel_job(job):
    (lib_path, a, b, model_path, alpha, threads, seed, opp_index, variant) = job
    global _LIB, _MODEL
    if "_LIB" not in globals():
        _LIB = load_lib(lib_path)
        _MODEL = Model(model_path, threads) if model_path else None
    lib, model = _LIB, _MODEL
    o = opponent_decks()[opp_index]
    mine = expand(NIGHTMARE)
    # variant: bit0 = 先攻の席、bit1 = A がどちらのデッキを持つか
    first = variant & 1
    a_seat = (variant >> 1) & 1
    # 席 0 は自分のデッキ、席 1 は相手役のデッキ
    cfgs = [a, b] if a_seat == 0 else [b, a]
    t = time.time()
    try:
        winner, bots, _, _, turns = play(lib, cfgs, [mine, o["card_ids"]], [NIGHTMARE_CLASS, o["class_id"]], seed, first, model, alpha)
    except Exception as e:  # noqa: BLE001
        return {"error": str(e), "seed": seed, "opp": o["class_name"], "variant": variant}
    res = {
        "seed": seed, "opp": o["class_name"], "opp_agent": o["agent"], "variant": variant, "turns": turns,
        "a_won": None if winner is None else int(winner == a_seat),
        "a_deck": "mine" if a_seat == 0 else "opp",
        "a_first": int(first == a_seat),
        "a_max_s": max(bots[a_seat].times, default=0), "b_max_s": max(bots[1 - a_seat].times, default=0),
        "a_sum_s": sum(bots[a_seat].times), "b_sum_s": sum(bots[1 - a_seat].times),
        "a_moves": len(bots[a_seat].times), "b_moves": len(bots[1 - a_seat].times),
        "seconds": time.time() - t, "peak_mb": peak_mb(),
    }
    for bot in bots:
        bot.close()
    return res


def cmd_duel(args):
    import multiprocessing as mp

    n_opp = len(opponent_decks())
    jobs = []
    for p in range(args.pairs):
        opp_index = (args.first_deck + p) % n_opp
        if os.environ.get("SWB_OPP_ONLY"):
            # 相手デッキを番号で絞る（例: SWB_OPP_ONLY=15,16,17 でビショップだけ）
            only = [int(x) for x in os.environ["SWB_OPP_ONLY"].split(",")]
            opp_index = only[p % len(only)]
        for variant in range(4):
            jobs.append((args.lib, args.a, args.b, args.model, args.alpha, args.onnx_threads, args.seed + p, opp_index, variant))
    out = open(args.out, "a", encoding="utf-8") if args.out else None
    wins = losses = draws = 0
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(duel_job, jobs), 1):
            if out:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                out.flush()
            if "error" in r:
                print("  失敗:", r, flush=True)
                continue
            if r["a_won"] is None:
                draws += 1
            elif r["a_won"]:
                wins += 1
            else:
                losses += 1
            n = wins + losses
            rate = wins / n if n else 0.0
            se = (rate * (1 - rate) / n) ** 0.5 if n else 0.0
            print(
                f"  {i}/{len(jobs)} 対{r['opp']} A{'勝' if r['a_won'] else '負'}  A {wins}勝{losses}敗 {rate * 100:.1f}%（±{se * 100:.1f}）"
                f"  1手最大 A {r['a_max_s']:.0f}秒 B {r['b_max_s']:.0f}秒  ピーク {r['peak_mb']:.0f}MB  経過 {time.time() - t0:.0f}秒",
                flush=True,
            )
    n = wins + losses
    rate = wins / n if n else 0.0
    se = (rate * (1 - rate) / n) ** 0.5 if n else 0.0
    print(f"A={args.a} 対 B={args.b}: {wins}勝{losses}敗{draws}分 A の勝率 {rate * 100:.1f}%（±{se * 100:.1f}）")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("bench", "equiv", "duel"):
        p = sub.add_parser(name)
        p.add_argument("--a", required=True, help="設定 A（例: 32/128 や 16/64,compact=0）")
        p.add_argument("--b", default=None, help="設定 B（duel では必須、equiv では比べる相手）")
        p.add_argument("--model", default=None, help="価値に使う ONNX（省略で手書き評価）")
        p.add_argument("--alpha", type=float, default=0.5)
        p.add_argument("--onnx-threads", type=int, default=1)
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--first-deck", type=int, default=0, help="相手デッキ（21 種）の開始位置")
        p.add_argument("--lib", default=None)
        p.add_argument("--games", type=int, default=2)
        p.add_argument("--max-moves", type=int, default=0)
        p.add_argument("--pairs", type=int, default=10, help="duel: 相手デッキ 1 つにつき 4 局（先後 × デッキの持ち替え）")
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--out", default=None, help="duel: 1 局ごとの結果を追記する JSONL")
    args = ap.parse_args()
    if args.cmd == "bench":
        cmd_bench(args)
    elif args.cmd == "equiv":
        sys.exit(1 if cmd_equiv(args) else 0)
    else:
        if not args.b:
            ap.error("duel には --b が必要です")
        cmd_duel(args)


if __name__ == "__main__":
    main()
