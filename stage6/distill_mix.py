"""段階6: クラスごとに別々に鍛えたモデルを、蒸留で 1 つのモデルにまとめる。

    python -B stage6/distill_mix.py --core /path/to/swb-core --ckpt /path/to/ppo/mix_v1 \
        --teachers '5=focus.onnx,6=bishop.onnx,*=allclass.onnx' \
        --decks opp_decks_allclass.json --my-decks my_decks_allclass.json --main-decks main_decks.json [--max-minutes 75]

手本はその局面で「いま手番の人のクラス」で選ぶ（5 ナイトメア → ナイトメア特化、6 ビショップ → ビショップ版、* それ以外 → 全クラス版）。
自分がナイトメアでも、相手（エルフなど）の手番の局面は全クラス版が手本になるので、「相手の読みだけ全クラス版」と同じ形が 1 つのモデルに入る。

- 学ぶもの: 手の確率（手本との KL）と価値。価値の手本は、両方の席のクラスの手本の平均（ナイトメア対エルフなら特化版と全クラス版の平均。
  実際の勝敗とのずれを測ると、どちらか片方より小さかった。--value-teacher acting で手番のクラスだけにできる）。
  価値の目標には、実際の対局の続きから計算した λ リターンも --outcome-mix だけ混ぜる。
- 局面: 自分の席はクラスの割合（--my-share）で、その中でも --main-decks（ランクマで実際に使う 40 枚）を多めに。
  半分の枠は手本が打ち、半分は生徒が打つ（生徒がたどり着く局面でも手本の答えを習うため）。
  一部の枠はたまにでたらめな手を混ぜる（探索が読む、普段は出ない局面のため。この枠の価値は手本だけを目標にする）。
- 始める重み: 手本それぞれと手本全部の平均の中で、手本に一番近いもの（--init auto）。3 つは同じモデルから分かれたので、平均も候補になる。
- できるもの: policy_latest.pt（train_ppo.py --init、eval_ppo.py、eval_exit.py で読める）と ppo_policy.onnx（ランクマの Bot 用。入出力はこれまでと同じ）。

--ckpt に last.pt があれば続きから。--max-minutes は続きからの分も合わせた学習時間。

    python -B stage6/distill_mix.py --eval-only ...   # 学習せずに、クラスごとに「まとめたモデル」と「手本（切り替え版）」の勝率を同じ対局で比べる
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import swb_core as sc
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "stage2", HERE.parent / "stage3", HERE.parent / "stage4"):
    if p.exists() and str(p) not in sys.path:
        sys.path.append(str(p))
from exit_common import CLASS_NAMES, export_onnx, load_model, net_dims  # noqa: E402
from train_ppo import A, OBS, Arena, Decks, atomic_save, deck_tuple, hm, jst, masked, policy_ckpt, sample  # noqa: E402
from plus import apply_class_boost  # noqa: E402

UPDATE_BASE = 100_000  # まとめたモデルの更新回数はここから数える（PPO の続きに使うとき、エントロピー係数が終わりの値のままになるように）


# ---------------------------------------------------------------- 手本

class Teachers:
    """'5=a.onnx,6=b.onnx,*=c.onnx' を読み、手番のクラスごとに手本の答えを返す。"""

    def __init__(self, spec: str, device):
        self.paths: dict[str, str] = dict(part.split("=", 1) for part in spec.split(","))
        if "*" not in self.paths:
            raise SystemExit("--teachers に '*=...'（ほかのクラスの手本）が必要です")
        uniq = list(dict.fromkeys(self.paths.values()))
        for p in uniq:
            if not Path(p).exists():
                raise SystemExit(f"手本がありません: {p}")
        self.nets = [load_model(p, device).eval() for p in uniq]
        table = [uniq.index(self.paths.get(str(c), self.paths["*"])) for c in range(8)]
        self.table = torch.tensor(table, device=device)
        self.names = [Path(p).name for p in uniq]

    @torch.no_grad()
    def __call__(self, obs: torch.Tensor, cls: torch.Tensor, other: torch.Tensor | None = None):
        """手は手番のクラス cls の手本。価値は cls の手本。other（相手のクラス）を渡すと、両方のクラスの手本の平均。"""
        lg = torch.zeros(len(obs), A, device=obs.device)
        v = torch.zeros(len(obs), device=obs.device)
        which = self.table[cls]
        which2 = which if other is None else self.table[other]
        for k, net in enumerate(self.nets):
            idx = ((which == k) | (which2 == k)).nonzero().squeeze(1)
            if len(idx):
                a, b = net(obs[idx])
                mine = which[idx] == k
                lg[idx[mine]] = a[mine]
                v[idx] += b * (0.5 * mine + 0.5 * (which2[idx] == k))
        return lg, v

    def describe(self) -> str:
        return "、".join(f"{CLASS_NAMES[int(c)] if c != '*' else 'ほか'} → {Path(p).name}" for c, p in self.paths.items())


# ---------------------------------------------------------------- 対局

class MixDecks(Decks):
    """自分の席を「クラスの割合 × main_decks を多めに」で引く。"""

    def __init__(self, path: Path, my_decks: Path, main_decks: Path | None, my_share: str, main_frac: float, class_boost: str, rng: random.Random):
        super().__init__(path, "", "uniform", 200.0, rng, my_decks)
        main = [deck_tuple(d) for d in json.loads(main_decks.read_text(encoding="utf-8"))["decks"]] if main_decks else []
        main_keys = {tuple(sorted(d[0])) for d in main}
        rest = [d for d in self.my_pool if tuple(sorted(d[0])) not in main_keys]
        self.my_pool = main + rest
        classes = sorted({d[1] for d in self.my_pool})
        share = {int(k): float(v) for k, v in (x.split(":") for x in my_share.split(",") if x)}
        others = [c for c in classes if c not in share]
        left = max(0.0, 1.0 - sum(share.values()))
        for c in others:
            share[c] = left / len(others)
        self.my_weights = []
        for k, d in enumerate(self.my_pool):
            n_main = sum(m[1] == d[1] for m in main)
            n_rest = sum(r[1] == d[1] for r in rest)
            if k < len(main):
                w = (main_frac if n_rest else 1.0) / n_main
            else:
                w = ((1 - main_frac) if n_main else 1.0) / n_rest
            self.my_weights.append(share[d[1]] * w)
        if class_boost:
            apply_class_boost(self, class_boost)

    def class_shares(self) -> str:
        def fmt(pool, ws):
            s: dict[int, float] = {}
            for d, w in zip(pool, ws):
                s[d[1]] = s.get(d[1], 0.0) + w
            tot = sum(s.values())
            return "、".join(f"{CLASS_NAMES[c]} {v / tot:.0%}" for c, v in sorted(s.items(), key=lambda x: -x[1]))
        return f"自分 {fmt(self.my_pool, self.my_weights)}｜相手 {fmt(self.pool, self.weights)}"


class MixArena(Arena):
    """両方の席のクラスも覚える Arena。"""

    def __init__(self, n: int, threads: int, decks, seed: int, rng: random.Random):
        self.cls = np.zeros((n, 2), np.int64)
        super().__init__(n, threads, decks, 0.0, seed, rng)

    def _new_pair(self, i: int):
        p = super()._new_pair(i)
        self.cls[i] = p[1], p[3]
        return p

    def acting_class(self, lo: int, hi: int) -> np.ndarray:
        return self.cls[np.arange(lo, hi), self.dp[lo:hi].astype(np.int64)]

    def waiting_class(self, lo: int, hi: int) -> np.ndarray:
        return self.cls[np.arange(lo, hi), 1 - self.dp[lo:hi].astype(np.int64)]


# ---------------------------------------------------------------- クラスごとの比べ合い

@torch.no_grad()
def duel(play_a, play_b, me_deck, opp_pool, games: int, threads: int, seed: int, device, max_steps: int = 4000,
         judges: dict | None = None):
    """a（me_deck）対 b（opp_pool を順番に）を Greedy で games 局。同じ引数なら山札の並びまで同じ。返り値は 1 局ごとの勝ち点（1 / 0.5 / 0）。
    judges（名前 → 価値を出す関数）を渡すと、出てきた全局面の価値と実際の勝敗の二乗誤差（1 局ごとの平均）も返す。"""
    seat = np.arange(games) % 2
    opp = [opp_pool[(i // 2) % len(opp_pool)] for i in range(games)]
    pairs = [(me_deck[0], me_deck[1], d[0], d[1]) if s == 0 else (d[0], d[1], me_deck[0], me_deck[1]) for s, d in zip(seat, opp)]
    cls = np.array([(p[1], p[3]) for p in pairs])
    env = sc.BatchEnv(pairs, [seed * 1_000_003 + i // 2 for i in range(games)], threads)
    obs, orc = np.zeros(games * OBS, np.uint8), np.zeros(games * sc.ORACLE_V4_SIZE, np.uint8)
    mask, rew = np.zeros(games * A, np.uint8), np.zeros(games, np.float32)
    done, dp = np.zeros(games, np.uint8), np.zeros(games, np.uint8)
    env.reset_rl_v4_into(obs, orc, mask, dp)
    fin, res = np.zeros(games, bool), np.full(games, 0.5)
    seen: list = []  # (局の番号, 自分の手番か, 価値…)
    for _ in range(max_steps):
        acting = dp.astype(np.int64)
        m = mask.reshape(games, A).astype(bool)
        act = m.argmax(1)
        for who, play in ((True, play_a), (False, play_b)):
            idx = np.flatnonzero(((acting == seat) == who) & ~fin & (m.sum(1) > 1))
            if len(idx):
                o = torch.from_numpy(obs.reshape(games, OBS)[idx]).to(device).float()
                c = torch.from_numpy(cls[idx, acting[idx]]).to(device)
                if judges:
                    c2 = torch.from_numpy(cls[idx, 1 - acting[idx]]).to(device)
                    seen.append((idx, np.full(len(idx), who), [f(o, c, c2).cpu().numpy() for f in judges.values()]))
                act[idx] = masked(play(o, c)[0], torch.from_numpy(m[idx]).to(device)).argmax(1).cpu().numpy()
        env.step_rl_v4_into(act.astype(np.int64), obs, orc, mask, rew, done, dp, start=0, end=games)
        new = done.astype(bool) & ~fin
        res[new] = np.where(rew[new] == 0, 0.5, ((rew[new] > 0) == (acting[new] == seat[new])).astype(float))
        fin |= new
        if fin.all():
            break
    if not judges:
        return res
    gi, me = np.concatenate([x[0] for x in seen]), np.concatenate([x[1] for x in seen])
    z = np.where(me, 1, -1) * (2 * res[gi] - 1)  # 手番側から見た結果
    n = np.maximum(1, np.bincount(gi, minlength=games))
    return res, {k: np.bincount(gi, (np.concatenate([x[2][j] for x in seen]) - z) ** 2, minlength=games) / n for j, k in enumerate(judges)}


def eval_by_class(student, teachers: Teachers, eval_decks: list, opp_pool: list, games: int, threads: int, device, seed: int = 4321) -> dict:
    """クラスごとに、まとめたモデルと手本を同じ対局（相手は切り替え版）で比べる。相手のデッキはクラス均等。"""
    by: dict[int, list] = {}
    for d in opp_pool:
        by.setdefault(d[1], []).append(d)
    order = [by[c][k % len(by[c])] for k in range(max(len(v) for v in by.values())) for c in sorted(by)]
    mix = lambda o, c: student(o)  # noqa: E731
    base = teachers.nets[int(teachers.table[0])]  # 全クラス版だけで打ったとき
    out: dict[str, dict] = {}
    for d in eval_decks:
        t0 = time.time()
        r_mix = duel(mix, teachers, d, order, games, threads, seed, device)
        r_t, err = duel(teachers, teachers, d, order, games, threads, seed, device,
                        judges={"mix": lambda o, c, c2: student(o)[1], "teacher": lambda o, c, c2: teachers(o, c)[1]})
        own = int(teachers.table[d[1]]) != int(teachers.table[0])
        r_all = duel(lambda o, c: base(o), teachers, d, order, games, threads, seed, device) if own else r_t
        diff = r_mix - r_t
        row = {"deck": d[2], "class_id": d[1], "games": games, "mix": round(float(r_mix.mean()), 4), "teacher": round(float(r_t.mean()), 4),
               "allclass": round(float(r_all.mean()), 4), "diff": round(float(diff.mean()), 4), "diff_se": round(float(diff.std() / math.sqrt(games)), 4),
               "value_mse": {k: round(float(e.mean()), 4) for k, e in err.items()}}
        out[f"{CLASS_NAMES[d[1]]}（{d[2]}）"] = row
        print(f"  {CLASS_NAMES[d[1]]}（{d[2]}）: まとめ {row['mix']:.1%}・手本 {row['teacher']:.1%}（差 {row['diff']:+.1%} ± {row['diff_se']:.1%}）"
              + (f"・全クラス版だけ {row['allclass']:.1%}" if own else "") + f"｜価値の誤差 {row['value_mse']['mix']:.3f}/{row['value_mse']['teacher']:.3f}｜{time.time() - t0:.0f} 秒", flush=True)
    return out


# ---------------------------------------------------------------- 学習

def kl_rows(tlp: torch.Tensor, slp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """KL(手本 ‖ 生徒)。合法手だけを足す（使えない手の −1e9 は精度が落ちるので混ぜない）。"""
    return (tlp.exp() * (tlp - slp)).masked_fill(~mask, 0.0).sum(1)


@torch.no_grad()
def choose_init(teachers: Teachers, decks, threads: int, device, value_coef: float) -> tuple[torch.nn.Module, str]:
    """手本それぞれと、手本全部の平均のうち、いろいろな局面で手本（切り替え）に一番近い重みを選ぶ。"""
    ar = MixArena(256, threads, decks, 990, random.Random(99))
    gen = torch.Generator(device=device).manual_seed(99)
    rows = []
    for t in range(240):
        obs, mask = ar.views()
        o, m = torch.from_numpy(obs.copy()).to(device), torch.from_numpy(mask.copy()).to(device).bool()
        c = torch.from_numpy(ar.acting_class(0, ar.n)).to(device)
        lg, v = teachers(o.float(), c, torch.from_numpy(ar.waiting_class(0, ar.n)).to(device))
        lg = masked(lg, m)
        if t % 8 == 7:
            rows.append((o, m, torch.log_softmax(lg, 1), v))
        ar.step(sample(lg, gen).cpu().numpy().astype(np.int64))
        ar.redeal(np.flatnonzero(ar.done))
    o, m, tlp, tv = (torch.cat(x) for x in zip(*rows))
    cands = {f"手本 {n}": net for n, net in zip(teachers.names, teachers.nets)}
    if len(teachers.nets) > 1 and len({net_dims(n) for n in teachers.nets}) == 1:
        avg = load_model(teachers.paths["*"], device)
        sds = [n.state_dict() for n in teachers.nets]
        avg.load_state_dict({k: sum(s[k] for s in sds) / len(sds) for k in sds[0]})
        cands["手本の平均"] = avg
    best = None
    for name, net in cands.items():
        lg, v = net(o.float())
        slp = torch.log_softmax(masked(lg, m), 1)
        kl, vm = kl_rows(tlp, slp, m).mean().item(), F.mse_loss(v, tv).item()
        agree = (slp.argmax(1) == tlp.argmax(1)).float().mean().item()
        print(f"  始める重みの候補 {name}: 一致 {agree:.1%}・KL {kl:.4f}・価値のずれ {vm ** 0.5:.3f}", flush=True)
        if best is None or kl + value_coef * vm < best[0]:
            best = (kl + value_coef * vm, name, net)
    h, h2 = net_dims(best[2])
    from train_bc import BCNet
    net = BCNet(h, h2).to(device)
    net.load_state_dict(best[2].state_dict())
    return net, best[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--teachers", required=True, help="'5=a.onnx,6=b.onnx,*=c.onnx'（数字は手番のクラス。.pt も可）")
    ap.add_argument("--decks", type=Path, required=True, help="相手の席のデッキ一覧（make_allclass_decks.py の --out）")
    ap.add_argument("--my-decks", type=Path, required=True, help="自分の席のデッキ一覧（同じく --my-out）")
    ap.add_argument("--main-decks", type=Path, help="ランクマで実際に使うデッキの一覧。同じクラスの中でこのデッキを --main-frac の割合で引く")
    ap.add_argument("--main-frac", type=float, default=0.5)
    ap.add_argument("--my-share", default="5:0.3,6:0.3", help="自分の席のクラスの割合。書かなかったクラスは残りを等分")
    ap.add_argument("--class-boost", default="", help="相手の席のクラスの重み（make_allclass_decks.py が出すもの）")
    ap.add_argument("--init", default="auto", help="auto（手本と平均から選ぶ）か、始める .pt / .onnx")
    ap.add_argument("--envs", type=int, default=8192)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--buffer", type=int, default=2_000_000, help="ためておく局面の数（GPU に置く。1 局面 2.1 KB ほど）")
    ap.add_argument("--minibatch", type=int, default=8192)
    ap.add_argument("--reuse", type=float, default=2.0, help="1 局面を平均で何回学習に使うか")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-end", type=float, default=1e-5)
    ap.add_argument("--value-coef", type=float, default=1.0)
    ap.add_argument("--value-teacher", choices=("both", "acting"), default="both", help="価値の手本。both = 両方の席のクラスの手本の平均 / acting = 手番のクラスの手本")
    ap.add_argument("--outcome-mix", type=float, default=0.25, help="価値の目標に λ リターンを混ぜる割合（0 = 手本の価値だけ）")
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--student-frac", type=float, default=0.5, help="生徒が打つ枠の割合（残りは手本が打つ）")
    ap.add_argument("--noise-frac", type=float, default=0.15, help="たまにでたらめな手を打つ枠の割合")
    ap.add_argument("--noise-eps", type=float, default=0.1)
    ap.add_argument("--max-minutes", type=float, default=75, help="学習時間（続きからの分も合わせて）")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--eval-games", type=int, default=2048, help="最後の比べ合いの、クラスごとの局数（0 = しない）")
    ap.add_argument("--eval-decks", type=Path, help="最後の比べ合いで持たせるデッキ（既定は main-decks と、ほかのクラスの my-decks の先頭）")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="")
    args = ap.parse_args()

    sc.load_bundle(str((args.core / "data" / "bundle.json").resolve()))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    args.ckpt.mkdir(parents=True, exist_ok=True)
    decks = MixDecks(args.decks, args.my_decks, args.main_decks, args.my_share, args.main_frac, args.class_boost, rng)
    teachers = Teachers(args.teachers, device)
    print(f"device={device}｜手本: {teachers.describe()}", flush=True)
    print(f"クラスの割合: {decks.class_shares()}", flush=True)

    if args.eval_decks:
        eval_decks = [deck_tuple(d) for d in json.loads(args.eval_decks.read_text(encoding="utf-8"))["decks"]]
    else:
        eval_decks = list({d[1]: d for d in reversed(decks.my_pool)}.values())  # クラスごとに先頭（main-decks が先）
        eval_decks.sort(key=lambda d: (d[1] not in (5, 6), d[1]))

    def final_eval(net) -> None:
        if args.eval_games <= 0:
            return
        print(f"クラスごとの比べ合い（モデル単体、相手は切り替え版、{args.eval_games:,} 局ずつ、まとめと手本は同じ対局。価値の誤差は実際の勝敗とのずれ まとめ/手本）", flush=True)
        res = eval_by_class(net.eval(), teachers, eval_decks, decks.pool, args.eval_games, args.threads, device)
        (args.ckpt / "eval_by_class.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    if args.eval_only:
        final_eval(load_model(args.ckpt / "policy_latest.pt", device))
        return

    # ---- 開始点
    last = args.ckpt / "last.pt"
    update = games = samples = 0
    trained = 0.0  # これまでの学習秒数
    if last.exists():
        st = torch.load(last, map_location="cpu", weights_only=False)
        if st["teachers"] != teachers.names:
            raise SystemExit(f"{args.ckpt} は別の手本（{st['teachers']}）で始めた学習です。いまの手本は {teachers.names}。学習の名前を変えてください")
        from train_bc import BCNet
        net = BCNet(*st["dims"]).to(device)
        net.load_state_dict(st["model"])
        update, games, samples, trained, init_name = st["update"], st["games"], st["samples"], st["trained"], st["init"]
        print(f"last.pt から再開: 更新 {update:,}・学習済み {hm(trained)}", flush=True)
    elif args.init == "auto":
        net, init_name = choose_init(teachers, decks, args.threads, device, args.value_coef)
        print(f"始める重み: {init_name}", flush=True)
    else:
        net, init_name = load_model(args.init, device), args.init
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    if last.exists():
        opt.load_state_dict(st["opt"])
    dims = net_dims(net)

    N, T = args.envs, args.horizon
    arena = MixArena(N, args.threads, decks, args.seed + 7 + update, rng)
    gen = torch.Generator(device=device).manual_seed(args.seed + update)
    student_slot = torch.rand(N, device=device, generator=gen) < args.student_frac
    noise_slot = torch.rand(N, device=device, generator=gen) < args.noise_frac
    cap = max(N * T, args.buffer // (N * T) * (N * T))
    B_obs = torch.zeros(cap, OBS, dtype=torch.uint8, device=device)
    B_mask = torch.zeros(cap, A, dtype=torch.bool, device=device)
    B_tlg = torch.zeros(cap, A, dtype=torch.float16, device=device)  # 手本のロジット（合法手の最大を 0 にそろえる）
    B_val = torch.zeros(cap, device=device)
    filled = pos = 0
    steps = max(1, round(args.reuse * N * T / args.minibatch))
    print(f"同時対戦 {N:,} × {T} 手 = {N * T:,} 局面/更新、1 更新で {steps} 回学習、ためる局面 {cap:,}｜threads={arena.env.threads}", flush=True)
    r_v, r_rew = torch.zeros(T, N, device=device), torch.zeros(T, N, device=device)
    r_done, r_dp = torch.zeros(T, N, device=device), torch.zeros(T, N, dtype=torch.long, device=device)
    stepper = ThreadPoolExecutor(1)
    hist = open(args.ckpt / "history.jsonl", "a")
    t_start = t_mark = t_log = time.time()
    limit = args.max_minutes * 60
    games_log = games
    # まだ学習に使っていない新しい局面での、クラスごとの一致（合計: 件数・一致・KL・価値の二乗誤差）
    fresh = torch.zeros(8, 5, dtype=torch.float64, device=device)

    def save_all(final: bool = False) -> None:
        atomic_save({"model": net.state_dict(), "opt": opt.state_dict(), "dims": dims, "update": update, "games": games, "samples": samples,
                     "trained": trained, "init": init_name, "teachers": teachers.names}, last)
        atomic_save(policy_ckpt(net, *dims, {"update": UPDATE_BASE + update, "games": games, "teachers": teachers.paths, "source": "distill_mix"}),
                    args.ckpt / "policy_latest.pt")
        hist.flush()
        if final:
            export_onnx(load_model(args.ckpt / "policy_latest.pt"), args.ckpt / "ppo_policy.onnx")
            (args.ckpt / "ppo_policy.json").write_text(json.dumps({
                "obs": "swb-core obs_v4 uint8[1792] as float32 0-255", "actions": A, "hidden": list(dims), "update": UPDATE_BASE + update,
                "distill_updates": update, "games": games, "teachers": teachers.paths, "init": init_name}, ensure_ascii=False, indent=1), encoding="utf-8")

    while trained < limit:
        # ---------------- 対局を T 手進め、手本の答えを書き込む（前半・後半に分け、対局とネットの計算を重ねる）
        net.eval()
        H = N // 2
        halves = [(0, H), (H, N)]

        def other_class(lo: int, hi: int):
            return torch.from_numpy(arena.waiting_class(lo, hi)).to(device) if args.value_teacher == "both" else None

        @torch.no_grad()
        def infer(t: int, lo: int, hi: int) -> np.ndarray:
            obs_np, mask_np = arena.views()
            o = torch.from_numpy(obs_np[lo:hi]).to(device)
            m = torch.from_numpy(mask_np[lo:hi]).to(device).bool()
            cls = torch.from_numpy(arena.acting_class(lo, hi)).to(device)
            of = o.float()
            tlg, tv = teachers(of, cls, other_class(lo, hi))
            slg, sv = net(of)
            tlg, slg = masked(tlg, m), masked(slg, m)
            multi = m.sum(1) > 1
            tlp, slp = torch.log_softmax(tlg, 1), torch.log_softmax(slg, 1)
            stat = torch.stack([multi.double(), ((tlp.argmax(1) == slp.argmax(1)) & multi).double(), kl_rows(tlp, slp, m).double(),
                                (sv - tv).double() ** 2, torch.ones_like(tv, dtype=torch.float64)], 1)
            fresh.index_add_(0, cls, stat)
            a = sample(torch.where(student_slot[lo:hi, None], slg, tlg), gen)
            if args.noise_eps > 0:
                rnd = noise_slot[lo:hi] & (torch.rand(hi - lo, device=device, generator=gen) < args.noise_eps)
                a = torch.where(rnd, sample(masked(torch.zeros_like(slg), m), gen), a)
            s = slice(pos + t * N + lo, pos + t * N + hi)
            B_obs[s], B_mask[s] = o, m
            B_tlg[s] = (tlg - tlg.max(1, keepdim=True).values).clamp(min=-60000).half()
            r_v[t, lo:hi] = tv
            r_dp[t, lo:hi] = torch.from_numpy(arena.dp[lo:hi].astype(np.int64)).to(device)
            return a.cpu().numpy().astype(np.int64)

        def after(t: int, lo: int, hi: int) -> int:
            r_rew[t, lo:hi] = torch.from_numpy(arena.rew[lo:hi]).to(device)
            r_done[t, lo:hi] = torch.from_numpy(arena.done[lo:hi].astype(np.float32)).to(device)
            di = np.flatnonzero(arena.done[lo:hi]) + lo
            arena.redeal(di)
            return len(di)

        # 片方の半分の手を計算している間に、もう片方の半分の対局を進める
        a0 = infer(0, *halves[0])
        for t in range(T):
            fut = stepper.submit(arena.step, a0, *halves[0])
            a1 = infer(t, *halves[1])
            fut.result()
            games += after(t, *halves[0])
            fut = stepper.submit(arena.step, a1, *halves[1])
            if t + 1 < T:
                a0 = infer(t + 1, *halves[0])
            fut.result()
            games += after(t, *halves[1])
        # ---------------- 価値の目標（手本の価値 ＋ λ リターン）
        with torch.no_grad():
            obs_np, _ = arena.views()
            v_next = teachers(torch.from_numpy(obs_np).to(device).float(), torch.from_numpy(arena.acting_class(0, N)).to(device),
                              other_class(0, N))[1]
            dp_next = torch.from_numpy(arena.dp.astype(np.int64)).to(device)
            adv = torch.zeros(N, device=device)
            tgt = torch.zeros(T, N, device=device)
            for t in reversed(range(T)):
                sign = torch.where(dp_next == r_dp[t], 1.0, -1.0)  # 次の手番が相手なら価値の向きを逆にする
                alive = 1.0 - r_done[t]
                delta = r_rew[t] + args.gamma * alive * sign * v_next - r_v[t]
                adv = delta + args.gamma * args.lam * alive * sign * adv
                tgt[t] = r_v[t] + adv
                v_next, dp_next = r_v[t], r_dp[t]
            w = args.outcome_mix * (~noise_slot).float()
            B_val[pos:pos + N * T] = ((1 - w) * r_v + w * tgt.clamp(-1, 1)).reshape(-1)
        pos = (pos + N * T) % cap
        filled = min(cap, filled + N * T)
        samples += N * T

        # ---------------- 学習
        net.train()
        frac = min(1.0, trained / limit)
        lr = args.lr_end + 0.5 * (args.lr - args.lr_end) * (1 + math.cos(math.pi * frac))
        lr *= min(1.0, (update + 1) / 20)
        for g in opt.param_groups:
            g["lr"] = lr
        ls = torch.zeros(2, device=device)
        for _ in range(steps):
            idx = torch.randint(0, filled, (args.minibatch,), device=device, generator=gen)
            m = B_mask[idx]
            lg, v = net(B_obs[idx].float())
            slp = torch.log_softmax(masked(lg, m), 1)
            tlp = torch.log_softmax(masked(B_tlg[idx].float(), m), 1)
            kl = kl_rows(tlp, slp, m).mean()
            vl = F.mse_loss(v, B_val[idx])
            opt.zero_grad(set_to_none=True)
            (kl + args.value_coef * vl).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            ls += torch.stack([kl.detach(), vl.detach()]) / steps
        update += 1
        now = time.time()
        trained += now - t_mark
        t_mark = now

        if update % args.log_every == 0 or trained >= limit:
            f = fresh.cpu().numpy().copy()
            fresh.zero_()
            tot = f.sum(0)
            by = {CLASS_NAMES[c]: {"agree": round(f[c, 1] / max(1, f[c, 0]), 4), "kl": round(f[c, 2] / max(1, f[c, 0]), 4),
                                   "value_rmse": round((f[c, 3] / max(1, f[c, 4])) ** 0.5, 4)} for c in range(1, 8) if f[c, 4]}
            row = {"time": now, "update": update, "trained": round(trained, 1), "games": games, "samples": samples, "lr": lr,
                   "loss_kl": round(ls[0].item(), 5), "loss_v": round(ls[1].item(), 5), "agree": round(tot[1] / tot[0], 4),
                   "kl": round(tot[2] / tot[0], 4), "value_rmse": round((tot[3] / tot[4]) ** 0.5, 4), "by_class": by}
            hist.write(json.dumps(row, ensure_ascii=False) + "\n")
            hist.flush()
            print(f"[{jst()}] 更新 {update:,}（{hm(trained)}/{hm(limit)}）｜手本と一致 {row['agree']:.1%}・KL {row['kl']:.4f}・価値のずれ {row['value_rmse']:.3f}｜"
                  + "・".join(f"{k[:2]} {v['agree']:.0%}" for k, v in by.items())
                  + f"｜{(games - games_log) / max(1e-9, now - t_log):,.0f} 局/秒", flush=True)
            t_log, games_log = now, games
        if update % args.save_every == 0:
            save_all()

    save_all(final=True)
    hist.close()
    print(f"学習を終えました。今回 {hm(time.time() - t_start)}、更新 {update:,}・{games:,} 局。{args.ckpt / 'policy_latest.pt'} と ppo_policy.onnx を保存しました", flush=True)
    final_eval(load_model(args.ckpt / "policy_latest.pt", device))


if __name__ == "__main__":
    main()
