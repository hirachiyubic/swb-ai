"""段階5: Transformer の方策（tfnet.py）を、段階3と同じ自己対戦 PPO で強くする。

    python -B train_ppo_tf.py --core /path/to/swb-core --ckpt /path/to/run \
        --distill-from /path/to/ppo/nm_v1/policy_latest.pt [--distill-updates 300] [--envs 8192] [--max-minutes 480]

段階3（train_ppo.py）との違いはネットだけ。PPO の設定（報酬は勝敗だけ、clip 0.2、γ 0.999、λ 0.95、AdamW 1e-4、
相手は今の自分 80%・過去の自分 20%、21 デッキ、両方の席を学習）と、対局の器・定点評価は train_ppo.py をそのまま使う。

始め方は 2 通り。
1. 写し（既定）: 最初の --distill-updates 回は、段階3の全結合 PPO（--distill-from）の手の確率と価値を真似る。
   はじめの半分は全結合が打ち（少しずつ Transformer に交代）、後半は Transformer が打った局面で全結合の答えに合わせる。
   そのあと PPO に切り替える。全結合と同じ強さから始まるので、PPO の伸びしろだけを見られる。
2. ゼロから: --distill-updates 0。ランダムなネットから PPO だけで学ぶ（ポケカ上位のやり方に近いが、時間がかかる）。

定点評価の基準（anchor.pt）は既定で --distill-from（全結合 PPO）。「全結合に何 % 勝つか」が 200 更新ごとに出る。
--ckpt に last.pt があれば続きから再開する。保存するものは train_ppo.py と同じ（policy_latest.pt・policy_best.pt・pool/・
history.jsonl・eval.jsonl・ppo_policy.onnx）。.pt には "arch": "tf" が入り、train_ppo.load_net / eval_ppo.py がそのまま読める。
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "stage3", HERE.parent / "stage2"):
    if p.exists():
        sys.path.insert(0, str(p))
import swb_core as sc  # noqa: E402
from tfnet import TfNet, export_onnx, load_tf, tf_ckpt  # noqa: E402
from train_ppo import (A, OBS, Arena, Decks, atomic_save, head_to_head, hm, jst, load_net, masked,  # noqa: E402
                       sample)
from plus import Pfsp, Plus, add_args, apply_class_boost, plus_enabled, upgo_advantage  # noqa: E402  （train_ppo の import で stage6 が sys.path に入る）


class MixDecks:
    """全クラス対全クラス。自分の席（Arena の my_seat）には frac の割合で固定のデッキ、残りは一覧から引く。相手の席は一覧から引く。"""

    def __init__(self, base: Decks, frac: float):
        self.base, self.frac, self.pool = base, frac, base.pool

    @property
    def me(self):
        b = self.base
        return b.me if b.rng.random() < self.frac else b.sample()

    def sample(self):
        return self.base.sample()

    def describe(self) -> str:
        n = {}
        for d, w in zip(self.base.pool, self.base.weights):
            n[d[3]] = n.get(d[3], 0) + w
        return "、".join(f"{k} {v:.0%}" for k, v in sorted(n.items(), key=lambda x: -x[1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--distill-from", type=Path, help="写す元の方策（段階3の policy_latest.pt など。全結合でも Transformer でも可）")
    ap.add_argument("--distill-updates", type=int, default=300, help="写しの更新回数（0 = ゼロから PPO）")
    ap.add_argument("--init", type=Path, help="Transformer の policy_latest.pt から続ける（別の RUN に引き継ぐとき）")
    ap.add_argument("--anchor", type=Path, help="定点評価の基準（既定は --distill-from。無ければ開始時の自分）")
    ap.add_argument("--decks", type=Path, default=HERE.parent / "data" / "train_decks.json",
                    help="学習で両方の席に配るデッキ（段階3の 21 デッキ＋ランクマで当たった相手。make_ranked_decks.py で作る）")
    ap.add_argument("--eval-decks", type=Path, default=HERE.parent / "data" / "opponent_decks.json",
                    help="定点評価の相手デッキ（段階3と同じ 21 デッキ。自分は --my-deck）")
    ap.add_argument("--my-deck", default="Nightmare-Champ", help="定点評価で使う自分のデッキ。学習では --my-deck-frac の割合で自分の席に配る")
    ap.add_argument("--my-deck-frac", type=float, default=0.2,
                    help="自分の席に --my-deck を配る割合。残りは --decks から（全クラス対全クラス）。1 = 段階3と同じく自分の席は固定")
    ap.add_argument("--deck-weighting", choices=("class", "rating", "uniform"), default="class",
                    help="class = 7 クラスを同じ割合で、クラスの中はデッキを同じ割合で / uniform = デッキごとに同じ / rating = レートが高いほど多く")
    ap.add_argument("--deck-temp", type=float, default=200.0)
    ap.add_argument("--learn", choices=("both", "mine"), default="both")
    # ネットの形
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--hist-per-side", type=int, default=16)
    ap.add_argument("--amp", type=int, default=1, help="1 = GPU では 16 ビットで計算（A100・L4 は bfloat16、T4 は float16＋損失のスケーリング）")
    # PPO（段階3と同じ既定値）
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--pipeline", type=int, default=1)
    ap.add_argument("--minibatch", type=int, default=8192)
    ap.add_argument("--micro-batch", type=int, default=2048, help="GPU メモリに載せる 1 回分（minibatch をこの大きさに分けて勾配をためる）")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--distill-lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-start", type=float, default=1e-3)
    ap.add_argument("--ent-end", type=float, default=1e-4)
    ap.add_argument("--ent-anneal", type=int, default=3000, help="PPO に入ってからの更新回数で数える")
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--past-frac", type=float, default=0.2)
    ap.add_argument("--snapshot-every", type=int, default=200)
    ap.add_argument("--opp-refresh", type=int, default=50)
    ap.add_argument("--pool-max", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-games", type=int, default=512)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--max-updates", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--torch-threads", type=int, default=0, help="PyTorch の CPU スレッド数（0 = 既定）。別の学習と同時に回すときに絞る")
    add_args(ap)
    args = ap.parse_args()
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)

    t_start = time.time()
    sc.load_bundle(str((args.core / "data" / "bundle.json").resolve()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    half = None
    if args.amp and device.type == "cuda":
        half = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    amp = (lambda: torch.autocast("cuda", dtype=half)) if half is not None else contextlib.nullcontext
    scaler = torch.amp.GradScaler("cuda", enabled=half == torch.float16)  # float16 は勾配が小さすぎて消えないよう損失を拡大する
    args.ckpt.mkdir(parents=True, exist_ok=True)
    (args.ckpt / "pool").mkdir(exist_ok=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    base = Decks(args.decks, args.my_deck, "uniform" if args.deck_weighting == "class" else args.deck_weighting, args.deck_temp, rng)
    if args.deck_weighting == "class":
        per = {}
        for d in base.pool:
            per[d[1]] = per.get(d[1], 0) + 1
        base.weights = [1.0 / (len(per) * per[d[1]]) for d in base.pool]
    if args.class_boost:
        print(f"デッキのクラスの割合（--class-boost {args.class_boost}）: {apply_class_boost(base, args.class_boost)}", flush=True)
    decks = MixDecks(base, args.my_deck_frac)
    eval_decks = Decks(args.eval_decks, args.my_deck, "rating", 200.0, random.Random(args.seed))  # 段階3の定点評価と同じ

    # ---- 開始点
    last = args.ckpt / "last.pt"
    state = torch.load(last, map_location="cpu", weights_only=False) if last.exists() else None
    init_ck = None
    if state:
        cfg = state["cfg"]
        print(f"last.pt から再開: 更新 {state['update']:,} 回目、対局 {state['games']:,}", flush=True)
    elif args.init:
        init_ck = torch.load(args.init, map_location="cpu", weights_only=False)
        if init_ck.get("arch") != "tf":
            raise SystemExit(f"--init {args.init} は Transformer の .pt ではありません（全結合から始めるなら --distill-from）")
        cfg = init_ck["cfg"]
    else:
        cfg = {"d_model": args.d_model, "layers": args.layers, "heads": args.heads, "ff": args.ff, "hist_per_side": args.hist_per_side}
    net = TfNet(**cfg).to(device)
    distill_updates = args.distill_updates if (args.distill_from and not args.init) else 0
    if state:
        net.load_state_dict(state["model"])
        distill_updates = state.get("distill_updates", distill_updates)
    elif init_ck:
        net.load_state_dict(init_ck["model"])
    if not state:
        anchor_src = args.anchor or args.distill_from
        if anchor_src:
            shutil.copyfile(anchor_src, args.ckpt / "anchor.pt")  # 全結合でもそのまま（load_net が形を見分ける）
            shutil.copyfile(anchor_src, args.ckpt / "pool" / "u0000000.pt")
        else:
            atomic_save(tf_ckpt(net, {"update": 0, "source": "random init"}), args.ckpt / "anchor.pt")
            atomic_save(tf_ckpt(net, {"update": 0}), args.ckpt / "pool" / "u0000000.pt")
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    update = games_total = samples_total = opt_steps = 0
    best = -1.0
    if init_ck and init_ck.get("update"):
        update, games_total = int(init_ck["update"]), int(init_ck.get("games", 0))
        print(f"{args.init} から続けます: 更新 {update:,} 回目・対局 {games_total:,}", flush=True)
    if state:
        opt.load_state_dict(state["opt"])
        update, games_total, samples_total, opt_steps, best = state["update"], state["games"], state["samples"], state["opt_steps"], state["best"]
        rng.setstate(state["rng"])
    plus = Plus(net, args).to(device) if plus_enabled(args) else None
    opt_plus = torch.optim.AdamW(plus.parameters(), lr=args.lr, weight_decay=1e-4) if plus is not None else None
    if plus is not None and state and state.get("plus"):
        plus.load_state_dict(state["plus"], strict=False)
        opt_plus.load_state_dict(state["opt_plus"])
        plus.warm_done = state.get("plus_warm", 10 ** 9)
    if plus is not None and plus.warming() and update >= distill_updates:
        print(f"隠れた情報を見る価値ネットを新しく作りました。はじめの {args.critic_warmup} 更新は方策を動かさず価値だけ学びます", flush=True)
    pfsp = Pfsp(args.pfsp, rng, state.get("pfsp") if state else None)
    teacher = None
    if update < distill_updates:
        if not args.distill_from or not args.distill_from.exists():
            raise SystemExit(f"写しの途中ですが --distill-from {args.distill_from} が見つかりません")
        teacher = load_net(args.distill_from, device).eval()
    anchor = load_net(args.ckpt / "anchor.pt", device).eval()
    n_params = sum(p.numel() for p in net.parameters())
    print(f"device={device}｜Transformer d={cfg['d_model']}・{cfg['layers']} 層・{net.n_tok} トークン（{n_params / 1e6:.1f}M パラメータ）"
          f"{'・' + str(half).split('.')[-1] if half is not None else ''}", flush=True)
    print(f"デッキ {len(decks.pool)} 種（{decks.describe()}）を両方の席に配る。自分の席の {args.my_deck_frac:.0%} は {eval_decks.me[3]} {eval_decks.me[2]}"
          f"｜定点評価は {eval_decks.me[2]} 対 {args.eval_decks.name} の {len(eval_decks.pool)} デッキ", flush=True)
    if distill_updates:
        print(f"はじめの {distill_updates:,} 更新は {args.distill_from} を写し、そのあと PPO（いま更新 {update:,}）", flush=True)

    def pool_files():
        return sorted((args.ckpt / "pool").glob("u*.pt"))

    def pick_past():
        f = pfsp.pick(pool_files())
        return load_net(f, device).eval(), f.stem

    def save_policy(path: Path, extra: dict) -> None:
        atomic_save(tf_ckpt(net, extra), path)

    past_net, past_name = pick_past()
    arena = Arena(args.envs, args.threads, decks, args.past_frac, args.seed + update, rng)
    past_slots = torch.from_numpy(arena.past).to(device)
    gen = torch.Generator(device=device).manual_seed(args.seed + update)
    N, T = args.envs, args.horizon
    print(f"同時対戦 {N:,}（うち過去の自分と {int(arena.past.sum()):,}）× {T} 手 = {N * T:,} サンプル/更新｜threads={arena.env.threads}", flush=True)

    b_obs = torch.zeros(T, N, OBS, dtype=torch.uint8, device=device)
    b_mask = torch.zeros(T, N, A, dtype=torch.bool, device=device)
    b_act = torch.zeros(T, N, dtype=torch.long, device=device)
    b_logp = torch.zeros(T, N, device=device)
    b_val = torch.zeros(T, N, device=device)  # GAE に使う価値（隠れた情報を見る価値ネットがあればその値）
    b_pval = torch.zeros(T, N, device=device)  # 公開の価値ヘッド（ONNX に出るほう）
    b_orc = torch.zeros(T, N, sc.ORACLE_V4_SIZE, dtype=torch.uint8, device=device) if plus is not None else None
    b_dp = torch.zeros(T, N, dtype=torch.long, device=device)
    b_learn = torch.zeros(T, N, dtype=torch.bool, device=device)
    b_rew = torch.zeros(T, N, device=device)
    b_done = torch.zeros(T, N, device=device)
    b_tlp = b_tv = None  # 写しの答え（全結合の log 確率と価値）
    stepper = ThreadPoolExecutor(1)
    counts = {"games": 0}
    vs_past = {"w": 0.0, "n": 0}
    micro = [args.micro_batch]

    hist_f = open(args.ckpt / "history.jsonl", "a")
    deadline = t_start + args.max_minutes * 60 if args.max_minutes > 0 else None
    t_log, games_log = time.time(), 0
    ep_stats = {"seat0_wins": 0, "seat1_wins": 0, "draws": 0, "turns": []}
    stop_reason = None

    def save_all(final: bool = False) -> None:
        atomic_save({"model": net.state_dict(), "opt": opt.state_dict(), "update": update, "games": games_total, "samples": samples_total,
                     "opt_steps": opt_steps, "best": best, "rng": rng.getstate(), "cfg": cfg, "distill_updates": distill_updates,
                     "plus": plus.state_dict() if plus is not None else None, "opt_plus": opt_plus.state_dict() if plus is not None else None,
                     "plus_warm": plus.warm_done if plus is not None else 0, "pfsp": pfsp.stats,
                     "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}, last)
        save_policy(args.ckpt / "policy_latest.pt", {"update": update, "games": games_total})
        hist_f.flush()
        if final:
            for src, name in (("policy_latest.pt", "ppo_policy.onnx"), ("policy_best.pt", "ppo_policy_best.onnx")):
                if (args.ckpt / src).exists():
                    export_onnx(load_tf(torch.load(args.ckpt / src, map_location="cpu", weights_only=False)), args.ckpt / name)
            (args.ckpt / "ppo_policy.json").write_text(json.dumps({
                "obs": "swb-core obs_v4 uint8[1792] as float32 0-255", "actions": A, "arch": "transformer", "cfg": cfg,
                "update": update, "games": games_total, "my_deck": eval_decks.me[2], "best_eval": best}, ensure_ascii=False, indent=1))

    while True:
        if deadline is not None and time.time() >= deadline:
            stop_reason = f"--max-minutes（{args.max_minutes:g} 分）に達した"
            break
        if args.max_updates and update >= args.max_updates:
            stop_reason = f"--max-updates（{args.max_updates:,}）に達した"
            break
        distilling = update < distill_updates
        if distilling and b_tlp is None:
            b_tlp = torch.zeros(T, N, A, dtype=torch.bfloat16, device=device)
            b_tv = torch.zeros(T, N, device=device)
        if not distilling and teacher is not None:  # 写しが終わった: PPO へ
            teacher, b_tlp, b_tv = None, None, None
            save_policy(args.ckpt / "pool" / f"u{update:07d}.pt", {"update": update})
            print(f"[{jst()}] 写しを終えて PPO に切り替えます（更新 {update:,}）", flush=True)
        beta = max(0.0, 1.0 - update / max(1, distill_updates / 2)) if distilling else 0.0  # 全結合が打つ割合
        t0 = time.time()
        net.eval()
        # ---------------- ロールアウト（段階3と同じく、前半・後半のスロットで対局と推論を重ねる）
        with torch.no_grad():
            H = N // 2 if args.pipeline else N
            halves = [(0, H), (H, N)] if args.pipeline else [(0, N)]

            def infer(lo: int, hi: int):
                obs_np, mask_np = arena.views()
                o = torch.from_numpy(obs_np[lo:hi]).to(device, non_blocking=True)
                m = torch.from_numpy(mask_np[lo:hi]).to(device, non_blocking=True).bool()
                dp = torch.from_numpy(arena.dp[lo:hi].astype(np.int64)).to(device)
                seat = torch.from_numpy(arena.my_seat[lo:hi]).to(device)
                with amp():
                    logits, v = net(o)
                lg, v = masked(logits.float(), m), v.float()
                pv, orc = v, None
                if plus is not None:
                    orc = torch.from_numpy(arena.orc.reshape(arena.n, -1)[lo:hi]).to(device, non_blocking=True)
                    v = plus.gae_value(v, o, orc)
                a = sample(lg, gen)
                out = {}
                if distilling:
                    tl, tv = teacher(o.float())
                    tlg = masked(tl.float(), m)
                    if beta > 0:
                        use_t = torch.rand(hi - lo, device=device, generator=gen) < beta
                        a = torch.where(use_t, sample(tlg, gen), a)
                    out["tlp"], out["tv"] = torch.log_softmax(tlg, 1), tv.float()
                opp_turn = past_slots[lo:hi] & (dp != seat)
                if opp_turn.any():
                    idx = opp_turn.nonzero().squeeze(1)
                    a[idx] = sample(masked(past_net(o[idx].float())[0].float(), m[idx]), gen)
                learn = m.sum(1) > 1
                if not distilling:
                    learn &= ~opp_turn
                if args.learn == "mine":
                    learn &= dp == seat
                logp = torch.log_softmax(lg, 1).gather(1, a[:, None]).squeeze(1)
                return {"o": o, "m": m, "a": a, "v": v, "pv": pv, "orc": orc, "dp": dp, "learn": learn, "logp": logp,
                        "a_np": a.cpu().numpy(), "acting": arena.dp[lo:hi].astype(np.int64), **out}

            def record(t: int, lo: int, hi: int, r: dict) -> None:
                b_obs[t, lo:hi], b_mask[t, lo:hi], b_act[t, lo:hi] = r["o"], r["m"], r["a"]
                b_val[t, lo:hi], b_dp[t, lo:hi], b_learn[t, lo:hi], b_logp[t, lo:hi] = r["v"], r["dp"], r["learn"], r["logp"]
                b_pval[t, lo:hi] = r["pv"]
                if b_orc is not None:
                    b_orc[t, lo:hi] = r["orc"]
                if "tlp" in r:
                    b_tlp[t, lo:hi], b_tv[t, lo:hi] = r["tlp"].to(torch.bfloat16), r["tv"]

            def after_step(t: int, lo: int, hi: int, acting: np.ndarray) -> None:
                b_rew[t, lo:hi] = torch.from_numpy(arena.rew[lo:hi]).to(device)
                b_done[t, lo:hi] = torch.from_numpy(arena.done[lo:hi].astype(np.float32)).to(device)
                di = np.flatnonzero(arena.done[lo:hi]) + lo
                if len(di):
                    for i in di:
                        r = arena.rew[i]
                        if r == 0:
                            ep_stats["draws"] += 1
                        else:
                            winner = acting[i - lo] if r > 0 else 1 - acting[i - lo]
                            ep_stats["seat0_wins" if winner == 0 else "seat1_wins"] += 1
                        if arena.past[i]:
                            vs_past["n"] += 1
                            vs_past["w"] += 0.5 if r == 0 else float(winner == arena.my_seat[i])
                    turns = arena.env.terminal_turns()
                    ep_stats["turns"] += [turns[i] for i in di if turns[i] is not None]
                    counts["games"] += len(di)
                    arena.redeal(di)

            pending = {0: infer(*halves[0])}
            for t in range(T):
                for k, (lo, hi) in enumerate(halves):
                    cur = pending.pop(k)
                    record(t, lo, hi, cur)
                    fut = stepper.submit(arena.step, cur["a_np"], lo, hi)
                    nk = (k + 1) % len(halves)
                    more = t + 1 < T or nk > k
                    if len(halves) > 1 and more:
                        pending[nk] = infer(*halves[nk])
                    fut.result()
                    after_step(t, lo, hi, cur["acting"])
                    if len(halves) == 1 and more:
                        pending[nk] = infer(*halves[nk])
            obs_np, _ = arena.views()
            o_next = torch.from_numpy(obs_np).to(device)
            with amp():
                v_next = torch.cat([net(o_next[s:s + 4096])[1].float() for s in range(0, N, 4096)])
            if plus is not None:
                v_next = plus.gae_value(v_next, o_next, torch.from_numpy(arena.orc.reshape(arena.n, -1)).to(device))
            dp_next = torch.from_numpy(arena.dp.astype(np.int64)).to(device)
            games_total += counts["games"]
            games_log += counts["games"]
            counts["games"] = 0

            adv = torch.zeros(T, N, device=device)
            last_adv = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                nv, ndp = (v_next, dp_next) if t == T - 1 else (b_val[t + 1], b_dp[t + 1])
                sign = torch.where(ndp == b_dp[t], 1.0, -1.0)
                nonterm = 1.0 - b_done[t]
                delta = b_rew[t] + args.gamma * sign * nv * nonterm - b_val[t]
                last_adv = delta + args.gamma * args.lam * sign * nonterm * last_adv
                adv[t] = last_adv
            ret = adv + b_val
            upgo = upgo_advantage(b_rew, b_done, b_val, b_dp, v_next, dp_next, args.gamma) if args.upgo > 0 and not distilling else None
        t_roll = time.time() - t0
        warming = plus is not None and plus.warming() and not distilling

        # ---------------- 更新（写しなら全結合の答えに合わせる、そうでなければ PPO）
        net.train()
        sel = b_learn.reshape(-1).nonzero().squeeze(1)
        n_s = len(sel)
        f_obs, f_mask, f_act = b_obs.reshape(-1, OBS), b_mask.reshape(-1, A), b_act.reshape(-1)
        f_logp, f_adv, f_ret, f_val = b_logp.reshape(-1), adv.reshape(-1), ret.reshape(-1), b_val.reshape(-1)
        ppo_update = update - distill_updates
        ent_coef = args.ent_end + (args.ent_start - args.ent_end) * max(0.0, 1.0 - ppo_update / max(1, args.ent_anneal))
        f_orc = b_orc.reshape(-1, b_orc.shape[-1]) if b_orc is not None else None
        f_upgo = upgo.reshape(-1) if upgo is not None else None
        stats = {"pg": 0.0, "vf": 0.0, "ent": 0.0, "kl": 0.0, "clipfrac": 0.0, "distill_kl": 0.0, "distill_acc": 0.0,
                 "vf_oracle": 0.0, "threat": 0.0, "upgo": 0.0}
        n_mb = 0
        base_lr = args.distill_lr if distilling else args.lr
        def run_minibatch(idx_mb, mbs: int) -> dict:
            st = dict.fromkeys(stats, 0.0)
            opt.zero_grad(set_to_none=True)
            if opt_plus is not None:
                opt_plus.zero_grad(set_to_none=True)
            n_all = len(idx_mb)
            # ミニバッチ全体で標準化（段階3と同じ）
            a_all = f_adv[idx_mb]
            a_mean, a_std = a_all.mean(), a_all.std() + 1e-8
            if f_upgo is not None:
                u_all = f_upgo[idx_mb]
                u_mean, u_std = u_all.mean(), u_all.std() + 1e-8
            for c in range(0, n_all, mbs):
                idx = idx_mb[c:c + mbs]
                w = len(idx) / n_all
                with amp():
                    logits, v = net(f_obs[idx])
                logits, v = logits.float(), v.float()
                lp_all = torch.log_softmax(masked(logits, f_mask[idx]), 1)
                p_all = lp_all.exp()
                ent = -(p_all * lp_all.clamp(min=-30)).sum(1).mean()
                extra = 0.0
                if plus is not None:  # 隠れた情報を見る価値ネット・脅威の予測（net の forward の直後に呼ぶ）
                    vf_plus, extra, pst = plus.losses(v, f_obs[idx], f_orc[idx], f_ret[idx])
                    for k, x in pst.items():
                        st[k] += x * w
                if distilling:
                    tlp = b_tlp.reshape(-1, A)[idx].float()
                    legal = f_mask[idx]
                    kl = (tlp.exp() * (tlp - lp_all)).masked_fill(~legal, 0).sum(1).mean()
                    vf = F.mse_loss(v, b_tv.reshape(-1)[idx])
                    loss = kl + args.vf_coef * vf + extra
                    with torch.no_grad():
                        st["distill_kl"] += kl.item() * w
                        st["distill_acc"] += (lp_all.argmax(1) == tlp.argmax(1)).float().mean().item() * w
                else:
                    lp = lp_all.gather(1, f_act[idx][:, None]).squeeze(1)
                    ratio = torch.exp(lp - f_logp[idx])
                    a_mb = (f_adv[idx] - a_mean) / a_std
                    pg = -torch.min(ratio * a_mb, ratio.clamp(1 - args.clip, 1 + args.clip) * a_mb).mean()
                    if f_upgo is not None:
                        u_mb = (f_upgo[idx] - u_mean) / u_std
                        pu = -torch.min(ratio * u_mb, ratio.clamp(1 - args.clip, 1 + args.clip) * u_mb).mean()
                        pg = pg + args.upgo * pu
                        st["upgo"] += pu.item() * w
                    vf = vf_plus if plus is not None else F.mse_loss(v, f_ret[idx])
                    loss = args.vf_coef * vf + extra
                    if not warming:  # 価値ネットのウォームアップ中は方策を動かさない
                        loss = loss + pg - ent_coef * ent
                    with torch.no_grad():
                        st["pg"] += pg.item() * w
                        st["kl"] += ((ratio - 1) - torch.log(ratio)).mean().item() * w
                        st["clipfrac"] += ((ratio - 1).abs() > args.clip).float().mean().item() * w
                scaler.scale(loss * w).backward()
                st["vf"] += vf.item() * w
                st["ent"] += ent.item() * w
            return st

        for _ in range(args.epochs):
            perm = sel[torch.randperm(n_s, device=device)]
            for s in range(0, n_s, args.minibatch):
                idx_mb = perm[s:s + args.minibatch]
                if len(idx_mb) < args.minibatch // 4:
                    continue
                for g in opt.param_groups:
                    g["lr"] = base_lr * min(1.0, (opt_steps + 1) / max(1, args.warmup))
                while True:  # GPU メモリが足りなければ 1 回分を半分にしてやり直す
                    try:
                        mb_stats = run_minibatch(idx_mb, micro[0])
                        break
                    except torch.cuda.OutOfMemoryError:
                        if micro[0] <= 128:
                            raise
                        opt.zero_grad(set_to_none=True)
                        torch.cuda.empty_cache()
                        micro[0] //= 2
                        print(f"GPU メモリが足りないので 1 回分を {micro[0]:,} に減らします", flush=True)
                for k, v in mb_stats.items():
                    stats[k] += v
                if not warming:  # ウォームアップ中は方策ネット（公開の価値ヘッドも）を動かさず、足した部品だけ学ぶ
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), args.max_grad_norm)
                    scaler.step(opt)
                if opt_plus is not None:
                    scaler.unscale_(opt_plus)
                    torch.nn.utils.clip_grad_norm_(plus.parameters(), args.max_grad_norm)
                    scaler.step(opt_plus)
                scaler.update()
                opt_steps += 0 if warming else 1
                n_mb += 1
        if plus is not None and (warming or distilling):
            plus.warm_done += 1  # 写しの間も価値ネットは学ぶので、ウォームアップに数える
        if not warming:
            update += 1
        samples_total += n_s
        with torch.no_grad():
            y, p = f_ret[sel], f_val[sel]
            ev = (1 - (y - p).var() / (y.var() + 1e-8)).item()
            pp = b_pval.reshape(-1)[sel]
            ev_pub = (1 - (y - pp).var() / (y.var() + 1e-8)).item()
        if vs_past["n"]:
            pfsp.record(past_name, vs_past["w"], vs_past["n"])
            vs_past["w"], vs_past["n"] = 0.0, 0
        row = {"update": update, "phase": "warmup" if warming else "distill" if distilling else "ppo", "games": games_total, "samples": samples_total,
               "learn_samples": n_s, **{k: v / max(1, n_mb) for k, v in stats.items()}, "explained_var": ev, "explained_var_public": ev_pub,
               "ent_coef": ent_coef,
               "lr": opt.param_groups[0]["lr"], "rollout_s": round(t_roll, 2), "update_s": round(time.time() - t0 - t_roll, 2),
               "past": past_name, "time": time.time()}
        hist_f.write(json.dumps(row) + "\n")
        hist_f.flush()  # 進み具合をノートブック側から読めるように毎回書き出す

        extra_log = ""
        if plus is not None:
            extra_log += f"（公開 {ev_pub:.2f}" + (f"・脅威の誤差 {row['threat']:.4f}" if args.threat_aux > 0 else "") + "）"
        if args.pfsp > 0 and pfsp.stats:
            extra_log += "｜PFSP 苦手: " + pfsp.describe()
        if warming:  # ウォームアップ中は更新回数を進めない（保存・評価もしない）
            print(f"[{jst()}] 価値ネットのウォームアップ {plus.warm_done}/{args.critic_warmup}｜価値の説明率 {ev:.2f}{extra_log}"
                  f"｜隠れた情報の価値の誤差 {row['vf_oracle']:.4f}", flush=True)
            continue

        if update % args.log_every == 0:
            dt = time.time() - t_log
            fin = ep_stats["seat0_wins"] + ep_stats["seat1_wins"] + ep_stats["draws"]
            s0 = ep_stats["seat0_wins"] / fin if fin else float("nan")
            mt = float(np.mean(ep_stats["turns"])) if ep_stats["turns"] else float("nan")
            left = f"｜止めるまで {hm(deadline - time.time())}" if deadline else ""
            what = (f"写し 一致 {row['distill_acc']:.1%}・KL {row['distill_kl']:.3f}" if distilling else
                    f"エントロピー {row['ent']:.3f}・KL {row['kl']:.4f}・clip {row['clipfrac']:.2f}")
            print(f"[{jst()}] 更新 {update:,}｜通算 {games_total / 1e6:.2f}M 局・{samples_total / 1e6:.1f}M 判断｜"
                  f"{games_log / dt:,.0f} 局/秒（対局 {row['rollout_s']:.1f} 秒・学習 {row['update_s']:.1f} 秒）｜席0の勝率 {s0:.1%}・平均 {mt:.1f} ターン｜"
                  f"{what}・価値の説明率 {ev:.2f}{extra_log}{left}", flush=True)
            t_log, games_log = time.time(), 0
            ep_stats = {"seat0_wins": 0, "seat1_wins": 0, "draws": 0, "turns": []}

        if update % args.snapshot_every == 0 and update > distill_updates:
            save_policy(args.ckpt / "pool" / f"u{update:07d}.pt", {"update": update})
            files = pool_files()
            while len(files) > args.pool_max:
                files[1].unlink()
                files = pool_files()
        if update % args.opp_refresh == 0:
            past_net, past_name = pick_past()

        if update % args.eval_every == 0 or update == distill_updates:
            net.eval()
            te = time.time()
            res = {"update": update, "games": games_total, "phase": row["phase"]}
            res["vs_bc"] = head_to_head(net, anchor, eval_decks, args.eval_games, args.threads, 777, device)
            older = [f for f in pool_files() if 0 < int(f.stem[1:]) <= update - 4 * args.snapshot_every]
            if older:
                res["vs_past_name"] = older[-1].stem
                res["vs_past"] = head_to_head(net, load_net(older[-1], device).eval(), eval_decks, args.eval_games, args.threads, 778, device)
            res["vs_random"] = head_to_head(net, None, eval_decks, max(64, args.eval_games // 4), args.threads, 779, device)
            score = res["vs_bc"]["win_rate"] or 0.0
            res["best"] = score > best
            if score > best:
                best = score
                save_policy(args.ckpt / "policy_best.pt", {"update": update, "games": games_total, "eval": res})
            res["seconds"] = round(time.time() - te, 1)
            with open(args.ckpt / "eval.jsonl", "a") as f:
                f.write(json.dumps(res) + "\n")
            vp = f"・{res['vs_past_name']} に {res['vs_past']['win_rate']:.1%}" if "vs_past" in res else ""
            print(f"[{jst()}] 定点評価（更新 {update:,}）: 基準（全結合）に {res['vs_bc']['win_rate']:.1%}"
                  f"（席0 {res['vs_bc']['seat0']:.1%}・席1 {res['vs_bc']['seat1']:.1%}）{vp}・ランダムに {res['vs_random']['win_rate']:.1%}"
                  f"{'（最高を更新、policy_best.pt に保存）' if res['best'] else ''}｜{res['seconds']} 秒", flush=True)

        if update % args.save_every == 0:
            save_all()

    save_all(final=True)
    hist_f.close()
    print(f"{stop_reason}ので保存して止めました。今回 {hm(time.time() - t_start)}、通算 更新 {update:,} 回・{games_total:,} 局。"
          f"同じコマンドで続きから再開します。ONNX: {args.ckpt / 'ppo_policy.onnx'}", flush=True)


if __name__ == "__main__":
    main()
