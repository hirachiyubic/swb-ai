"""段階3: BC の方策から始めて、swb-core の自己対戦 PPO で強くする。

    python -B train_ppo.py --core /path/to/swb-core --init /path/to/bc/ckpt/.../best.pt --ckpt /path/to/ppo/run \
        [--envs 4096] [--horizon 32] [--max-minutes 170]

Kaggle ポケカAIコンペ上位（1位・2位・8位）の設定に合わせている。
- 報酬は勝敗だけ（勝ち +1 / 負け -1 / 引き分け・打ち切り 0）。途中の報酬は入れない。
- PPO: clip 0.2、γ 0.999、GAE λ 0.95、AdamW 1e-4（ウォームアップ 500 ステップ）、勾配ノルム 1.0、
  同時対戦 4,096 × ロールアウト 32 手 = 約 13 万サンプルを、8,192 のミニバッチで 1 エポック。
- 相手は「今の自分」80%・「過去の自分」20%。過去の自分との対局では、相手側の手は学習に使わない（on-policy を守る）。
- 相手デッキは data/opponent_decks.json（SV AiRENA ランキング上位 7 クラス × 3）から、レートが高いほど多めに引く。
- 自己対戦の局では両方の席の手を学習する（--learn both）。自分のデッキの席だけにするなら --learn mine（特化学習）。

ネットワークは段階2の BCNet（V4 観察 1,792 → 112 行動ロジット＋価値）そのもの。だから BC の best.pt から始められ、
書き出す ONNX も BC と同じ形（C# の ArenaPolicyBot でそのまま動く）。

--ckpt に last.pt があれば続きから再開する（Colab が切れても同じコマンドで続きから）。保存するもの:
    last.pt            再開用（重み・最適化・相手プール・乱数）
    policy_latest.pt   最新の方策（eval_ppo.py / eval_bc.py で読める形）
    policy_best.pt     定点評価で一番よかった方策
    pool/u*.pt         過去の自分（相手プール）
    history.jsonl      1 更新ごとの記録、eval.jsonl 定点評価の記録
    ppo_policy.onnx    終了時に policy_latest を書き出したもの（ppo_policy_best.onnx も）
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
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import swb_core as sc
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "stage2"):
    if (p / "train_bc.py").exists():
        sys.path.insert(0, str(p))
        break
from train_bc import BCNet, export_onnx  # noqa: E402

for p in (HERE, HERE.parent / "stage6"):  # 段階6の部品（Colab では同じフォルダに置く）
    if (p / "plus.py").exists():
        sys.path.insert(0, str(p))
        break
from plus import Pfsp, Plus, add_args, apply_class_boost, plus_enabled, upgo_advantage  # noqa: E402

OBS = sc.OBS_V4_SIZE
ORC = sc.ORACLE_V4_SIZE
A = sc.ACTION_SIZE
assert OBS == 1792 and A == 112, "swb-core の観察・行動の形が段階2と違う"

JST = timezone(timedelta(hours=9))

# SV AiRENA 1位 Nemesis-Champ と同じ40枚（段階0〜2と同じ）
NEMESIS_DECK = {
    10503210: 3, 10573310: 3, 10574120: 3, 10874110: 2, 10874120: 3,
    10974120: 2, 11002110: 1, 11003210: 3, 11071110: 3, 11072110: 3,
    11072310: 2, 11073110: 3, 11073310: 3, 11074110: 3, 11074120: 3,
}


def jst(ts: float | None = None) -> str:
    return datetime.fromtimestamp(ts or time.time(), JST).strftime("%m/%d %H:%M")


def hm(sec: float) -> str:
    sec = max(0, int(sec))
    return f"{sec // 3600}時間{sec % 3600 // 60:02d}分" if sec >= 3600 else f"{sec // 60}分"


# ---------------------------------------------------------------- デッキ

def deck_tuple(d: dict) -> tuple:
    return (list(d["card_ids"]), int(d["class_id"]), d.get("agent", ""), d.get("class_name", str(d["class_id"])), d.get("rating", 0))


class Decks:
    """自分のデッキと相手デッキの抽選。

    my_decks（デッキ一覧の JSON）を渡すと、自分の席には 1 局ごとにその中から引く（全クラスを使う学習用）。
    重みはクラスごとに同じ割合、クラスの中はデッキごとに同じ割合。そのときの me は引くたびに変わるので、1 局の中では 1 回だけ読むこと。
    me_from を渡すと、my_deck を相手の一覧ではなくその一覧から探す（評価で、相手の一覧に無い自分のデッキを使うとき）。
    """

    def __init__(self, path: Path, my_deck: str, weighting: str, temp: float, rng: random.Random, my_decks: Path | None = None,
                 me_from: Path | None = None):
        data = json.loads(path.read_text(encoding="utf-8"))["decks"]
        self.pool = [deck_tuple(d) for d in data]
        self.old = {tuple(d["card_ids"]) for d in data if d.get("kind") == "old"}  # いままでのデッキ（段階12。--ref-old）
        self.my_pool, self.my_weights = [], []
        if my_decks:
            self.my_pool = [deck_tuple(d) for d in json.loads(Path(my_decks).read_text(encoding="utf-8"))["decks"]]
            if not self.my_pool:
                raise SystemExit(f"--my-decks {my_decks} にデッキがありません")
            n_cls: dict[int, int] = {}
            for d in self.my_pool:
                n_cls[d[1]] = n_cls.get(d[1], 0) + 1
            self.my_weights = [1.0 / (len(n_cls) * n_cls[d[1]]) for d in self.my_pool]
            raw = json.loads(Path(my_decks).read_text(encoding="utf-8"))["decks"]
            if all("w" in d for d in raw):  # 一覧に重みがあれば、クラスの中はその割合で引く（クラスどうしは同じ割合のまま）
                s: dict[int, float] = {}
                for d in raw:
                    s[int(d["class_id"])] = s.get(int(d["class_id"]), 0.0) + d["w"]
                self.my_weights = [d["w"] / (len(s) * s[int(d["class_id"])]) for d in raw]
            self._me = self.my_pool[0]
        elif my_deck.lower() == "nemesis":
            ids = [cid for cid, n in sorted(NEMESIS_DECK.items()) for _ in range(n)]
            self._me = (ids, 7, "nemesis", "ネメシス", 0)
        else:
            src = [deck_tuple(d) for d in json.loads(Path(me_from).read_text(encoding="utf-8"))["decks"]] if me_from else self.pool
            hit = [d for d in src if d[2] == my_deck]
            if not hit:
                names = ", ".join(d[2] for d in src)
                raise SystemExit(f"--my-deck {my_deck} が {me_from or path} にありません。nemesis か次のどれか: {names}")
            self._me = hit[0]
        if weighting == "uniform":
            w = [1.0] * len(self.pool)
        else:  # レートが高いデッキほど多く当たる（上位に多い型ほど対戦でもよく当たる、という近似）
            top = max(d[4] for d in self.pool)
            w = [math.exp((d[4] - top) / temp) for d in self.pool]
        s = sum(w)
        self.weights = [x / s for x in w]
        self.rng = rng

    @property
    def me(self):
        if self.my_pool:
            return self.rng.choices(self.my_pool, self.my_weights)[0]
        return self._me

    def my_label(self) -> str:
        if not self.my_pool:
            return f"{self._me[3]} {self._me[2]}"
        n: dict[str, int] = {}
        for d in self.my_pool:
            n[d[3]] = n.get(d[3], 0) + 1
        return f"{len(self.my_pool)} デッキから 1 局ごとに（クラス均等: " + "、".join(f"{k} {v}" for k, v in n.items()) + "）"

    def sample(self):
        return self.rng.choices(self.pool, self.weights)[0]

    def describe(self) -> str:
        top = sorted(zip(self.weights, self.pool), key=lambda x: -x[0])[:5]
        return "、".join(f"{d[3]} {d[2]} {w:.0%}" for w, d in top)


# ---------------------------------------------------------------- 方策

def card_net():
    if (HERE.parent / "stage12").exists():
        sys.path.insert(0, str(HERE.parent / "stage12"))
    import card_net as m
    return m


def load_net(path: Path, device) -> BCNet:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("arch") == "tf":  # 段階5の Transformer（stage5/tfnet.py）。入出力は BCNet と同じ
        if (HERE.parent / "stage5").exists():
            sys.path.insert(0, str(HERE.parent / "stage5"))
        from tfnet import load_tf
        return load_tf(ck).to(device)
    if ck.get("arch") == "card":  # 段階12（stage12/card_net.py）。入出力は BCNet と同じ
        return card_net().load_card(ck).to(device)
    a = ck["args"]
    net = BCNet(a["hidden"], a["hidden2"])
    net.load_state_dict(ck["model"])
    return net.to(device)


def policy_ckpt(net: BCNet, hidden: int, hidden2: int, extra: dict) -> dict:
    """eval_bc.py / eval_ppo.py がそのまま読める形。"""
    model = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    if hasattr(net, "mix"):  # CardNet
        return {"arch": "card", "model": model, "args": card_net().card_args(net), **extra}
    return {"model": model, "args": {"hidden": hidden, "hidden2": hidden2}, **extra}


def masked(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~mask, -1e9)


def sample(logits: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    u = torch.rand(logits.shape, device=logits.device, generator=gen).clamp_(1e-20, 1.0)
    return (logits - torch.log(-torch.log(u))).argmax(1)


def atomic_save(obj, path: Path, keep: Path | None = None) -> None:
    """途中で切れても壊れたファイルを残さない。keep を渡すと、いまのファイルをその名前で残してから置き換える。"""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    if keep is not None and path.exists():
        os.replace(path, keep)
    os.replace(tmp, path)


# ---------------------------------------------------------------- 対局の器

class Arena:
    """BatchEnv を包む。各スロットの「自分の席」「過去の自分と戦う枠か」を覚え、終局ごとにデッキと先後を引き直す。"""

    def __init__(self, n: int, threads: int, decks: Decks, past_frac: float, seed: int, rng: random.Random,
                 second_frac: float = 0.5):
        self.n, self.decks, self.rng, self.second_frac = n, decks, rng, second_frac
        self.next_seed = seed * 1_000_003
        self.past = np.zeros(n, bool)
        self.past[: int(round(n * past_frac))] = True
        rng.shuffle(self.past)  # 枠の割り当ては固定（過去の自分との対局が常に約 20%）
        self.my_seat = np.zeros(n, np.int64)
        self.opp_class = np.zeros(n, np.int64)
        self.old_deck = np.zeros((n, 2), bool)  # 席ごとに、いままでのデッキ（一覧の kind が old）を持っているか
        pairs = [self._new_pair(i) for i in range(n)]
        self.env = sc.BatchEnv(pairs, self._seeds_for(list(range(n))), threads)
        self.obs = np.zeros(n * OBS, np.uint8)
        self.orc = np.zeros(n * ORC, np.uint8)
        self.mask = np.zeros(n * A, np.uint8)
        self.rew = np.zeros(n, np.float32)
        self.done = np.zeros(n, np.uint8)
        self.dp = np.zeros(n, np.uint8)
        self.env.reset_rl_v4_into(self.obs, self.orc, self.mask, self.dp)
        self.second = self.dp != self.my_seat  # 自分が後攻か（最初に手番が来るのは先攻）

    def _seeds(self, k: int) -> list[int]:
        s = list(range(self.next_seed, self.next_seed + k))
        self.next_seed += k
        return s

    def _seeds_for(self, idx: list[int]) -> list[int]:
        """自分が後攻になる割合が second_frac になるように種を選ぶ。

        先攻の席は swb-core が種から決める（席 0 が先攻とは限らない）。中身は Python の random と同じなので、先に計算できる。"""
        if self.second_frac == 0.5:
            return self._seeds(len(idx))
        out = []
        for i in idx:
            seat = int(self.my_seat[i])
            want = 1 - seat if self.rng.random() < self.second_frac else seat
            while random.Random(self.next_seed).randrange(2) != want:
                self.next_seed += 1
            out += self._seeds(1)
        return out

    def _new_pair(self, i: int):
        me, opp = self.decks.me, self.decks.sample()
        seat = int(self.rng.random() < 0.5)
        self.my_seat[i], self.opp_class[i] = seat, opp[1]
        if self.decks.old:
            self.old_deck[i, seat], self.old_deck[i, 1 - seat] = tuple(me[0]) in self.decks.old, tuple(opp[0]) in self.decks.old
        return (me[0], me[1], opp[0], opp[1]) if seat == 0 else (opp[0], opp[1], me[0], me[1])

    def step(self, actions: np.ndarray, a: int = 0, b: int | None = None) -> None:
        """スロット [a, b) を1手進める（actions は長さ b-a）。swb-core は GIL を外すので、別スレッドから呼べば推論と重なる。"""
        b = self.n if b is None else b
        self.env.step_rl_v4_into(actions, self.obs[a * OBS:b * OBS], self.orc[a * ORC:b * ORC], self.mask[a * A:b * A],
                                 self.rew[a:b], self.done[a:b], self.dp[a:b], start=a, end=b)
        e = self.env.errors()
        err = (np.frombuffer(e, np.uint8) if isinstance(e, (bytes, bytearray)) else np.asarray(e, np.uint8))[a:b]
        if err.any():
            raise RuntimeError(f"swb-core が手を受け付けなかった: スロット {np.flatnonzero(err)[:5].tolist()}、コード {err[err > 0][:5].tolist()}")

    def redeal(self, idx: np.ndarray) -> None:
        """終局したスロットのデッキと先後を引き直し、新しい局の観察を書き込む。"""
        if len(idx) == 0:
            return
        idx = [int(i) for i in idx]
        self.env.reconfigure_slots(idx, [self._new_pair(i) for i in idx], self._seeds_for(idx))
        for i in idx:
            self.env.reset_rl_v4_into(self.obs[i * OBS:(i + 1) * OBS], self.orc[i * ORC:(i + 1) * ORC],
                                      self.mask[i * A:(i + 1) * A], self.dp[i:i + 1], start=i, end=i + 1)
            self.second[i] = self.dp[i] != self.my_seat[i]

    def old_turn(self, a: int, b: int) -> np.ndarray:
        """スロット [a, b) で、いま手番の席がいままでのデッキを持っているか。"""
        return self.old_deck[np.arange(a, b), self.dp[a:b]]

    def extra_pp_rule(self) -> None:
        """エクストラPPを、本番（SV AiRENA）と同じ使い方だけにする。

        本番では「足りないときに自動で使われる」ので、先に押して持っておくことはできない。swb-core では先に押せるため、
        後攻だけ、本番に出てこない局面（押しただけで使っていない）で学んでいた。そこで、
        - 押せるのは、押せば出せるようになる手があるときだけ
        - 押したら、次はエクストラPPを使う手だけ
        にする。どちらも手を選べないようにするだけで、対局の進み方は変えない。"""
        o, m = self.obs.reshape(self.n, OBS), self.mask.reshape(self.n, A)
        held = np.flatnonzero((o[:, 30] & 32 != 0) & (o[:, 3] == 1))
        if len(held):
            use = m[held] & (o[held, 657:657 + 2 * A:2] >> 5 & 1)
            some = use.any(1)
            m[held[some]] = use[some]
        i = np.flatnonzero(m[:, A - 1])
        hand = o[i][:, 92:182].reshape(-1, 9, 10)
        clear = ((hand[..., :2].any(2)) & (hand[..., 2] == o[i, 12][:, None] + 1)).any(1)  # コストがちょうど 1 足りない札がある
        for i in i[~clear]:  # それ以外（エンハンスや起動など）は、写しで 1 手進めて確かめる
            g = self.env.game(int(i)).clone_game()
            g.step(A - 1)
            flags = np.frombuffer(g.observation_v4(), np.uint8)[657:657 + 2 * A:2]
            if not (np.frombuffer(g.mask(), np.uint8) & (flags >> 5 & 1)).any():
                m[i, A - 1] = 0

    def views(self):
        n = self.n
        self.extra_pp_rule()
        return self.obs.reshape(n, OBS), self.mask.reshape(n, A)


# ---------------------------------------------------------------- 定点評価

@torch.no_grad()
def head_to_head(net_a: BCNet, net_b, decks: Decks, games: int, threads: int, seed: int, device, max_steps: int = 4000) -> dict:
    """net_a（自分のデッキ）対 net_b（相手デッキ）を Greedy で games 局。net_b=None はランダム。席は半々。"""
    rng = random.Random(seed)
    ar = Arena(games, threads, decks, 0.0, seed, rng)
    ar.my_seat[:] = np.arange(games) % 2  # 先後（席）を正確に半々にする
    ar.env.reconfigure_slots(list(range(games)), [
        (me[0], me[1], *d[:2]) if s == 0 else (*d[:2], me[0], me[1])
        for s, d, me in zip(ar.my_seat, (decks.sample() for _ in range(games)), (decks.me for _ in range(games)))], ar._seeds(games))
    ar.env.reset_rl_v4_into(ar.obs, ar.orc, ar.mask, ar.dp)
    finished = np.zeros(games, bool)
    result = np.zeros(games, np.int8)  # 自分から見て +1 / -1 / 0
    gen = np.random.default_rng(seed)
    for _ in range(max_steps):
        obs, mask = ar.views()
        dp = ar.dp.astype(np.int64)
        o = torch.from_numpy(obs).to(device).float()
        m = torch.from_numpy(mask).to(device).bool()
        a = masked(net_a(o)[0], m).argmax(1).cpu().numpy()
        mine = dp == ar.my_seat
        if net_b is None:
            for i in np.flatnonzero(~mine):
                a[i] = gen.choice(np.flatnonzero(mask[i]))
        else:
            b = masked(net_b(o)[0], m).argmax(1).cpu().numpy()
            a = np.where(mine, a, b)
        acting = dp.copy()
        ar.step(a.astype(np.int64))
        for i in np.flatnonzero(ar.done.astype(bool) & ~finished):
            r = ar.rew[i]
            win = 0 if r == 0 else (1 if (r > 0) == (acting[i] == ar.my_seat[i]) else -1)
            result[i], finished[i] = win, True
        if finished.all():
            break
    seat = ar.my_seat
    wr = lambda sel: float((result[sel & finished] == 1).mean()) if (sel & finished).any() else None  # noqa: E731
    return {"games": int(finished.sum()), "win_rate": wr(np.ones(games, bool)), "seat0": wr(seat == 0), "seat1": wr(seat == 1),
            "draws": int(((result == 0) & finished).sum()), "unfinished": int((~finished).sum())}


# ---------------------------------------------------------------- 学習本体

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=Path, required=True)
    ap.add_argument("--init", type=Path, help="開始する方策（BC の best.pt か、PPO の policy_latest.pt）。--ckpt に last.pt があればそちらを優先。"
                    "policy_latest.pt なら更新回数・局数を引き継ぐ（エントロピー係数のアニーリングが続きになる。最適化の状態は新しく作る）")
    ap.add_argument("--anchor", type=Path, help="定点評価の基準にする方策（既定は --init。PPO の途中から始めるときは BC の best.pt を指定）")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--decks", type=Path, default=HERE.parent / "data" / "opponent_decks.json")
    ap.add_argument("--my-deck", default="Nightmare-Champ", help="自分のデッキ（opponent_decks.json の agent 名か nemesis）")
    ap.add_argument("--my-decks", type=Path, help="自分の席に配るデッキの一覧（JSON）。1 局ごとにクラス均等で引く（全クラスを使う学習）。指定すると --my-deck は使わない")
    ap.add_argument("--my-deck-file", type=Path, help="--my-deck を相手の一覧ではなくこの一覧から探す")
    ap.add_argument("--my-boost", default="", help="--my-decks のクラスの倍率（クラス均等にしたあとに掛ける）。例 '7:3'")
    ap.add_argument("--deck-weighting", choices=("rating", "uniform"), default="rating")
    ap.add_argument("--deck-temp", type=float, default=200.0, help="レート重みの温度（レート差がこの値で e 倍）")
    ap.add_argument("--learn", choices=("both", "mine"), default="both", help="自己対戦で学習に使う席（both = 両方 / mine = 自分のデッキだけ）")
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--pipeline", type=int, default=1, help="1 = 対局（CPU）と推論（GPU）を重ねる / 0 = 順番に")
    ap.add_argument("--minibatch", type=int, default=8192)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500, help="学習率のウォームアップ（最適化ステップ数）")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-start", type=float, default=1e-3, help="エントロピー係数（はじめ）")
    ap.add_argument("--ent-end", type=float, default=1e-4, help="エントロピー係数（--ent-anneal 更新後。1位の値）")
    ap.add_argument("--ent-anneal", type=int, default=3000)
    ap.add_argument("--anneal-games", type=float, default=0, help="エントロピー係数と学習率を、更新回数ではなく通算の対局数で下げる。この対局数で --ent-end・--lr-end に着く（段階14）")
    ap.add_argument("--lr-end", type=float, default=0, help="--anneal-games で下げきったときの学習率（0 = 下げない）")
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--past-frac", type=float, default=0.2, help="過去の自分と戦う局の割合")
    ap.add_argument("--fixed-opp", type=Path, help="過去の自分の代わりに、いつもこの方策（.pt）を相手にする（段階9。割合は --past-frac）")
    ap.add_argument("--rule-frac", type=float, default=0.0, help="ルールBot と戦う局の割合（段階11。stage11/rule_arena.py）")
    ap.add_argument("--rule-decks", type=Path, help="ルールBot に持たせるデッキの一覧（plan 付き）")
    ap.add_argument("--rule-workers", type=int, default=os.cpu_count(), help="ルールBot を動かすプロセス数")
    ap.add_argument("--second-frac", type=float, default=0.5, help="自分が後攻になる局の割合")
    ap.add_argument("--opp-value", type=int, default=0, help="1 = 過去の自分・--fixed-opp の手番の局面でも価値だけは学ぶ（探索は相手番の局面も採点するため）")
    ap.add_argument("--ref", type=Path, help="この方策（.pt）から離れすぎないようにする。--ref-coef と一緒に使う")
    ap.add_argument("--ref-coef", type=float, default=0.0, help="KL(--ref ‖ 今の方策) の重み")
    ap.add_argument("--ref-old", type=Path, help="いままでのデッキ（一覧の kind が old）を持つ席だけ、この方策（.pt）から離れすぎないようにする（段階12）")
    ap.add_argument("--ref-old-coef", type=float, default=0.2, help="KL(--ref-old ‖ 今の方策) の重み")
    ap.add_argument("--snapshot-every", type=int, default=200, help="この更新回数ごとに相手プールへ加える")
    ap.add_argument("--opp-refresh", type=int, default=50, help="この更新回数ごとに過去の自分を引き直す")
    ap.add_argument("--pool-max", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-games", type=int, default=512)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--max-minutes", type=float, default=0, help="この時間で保存して止める（0 = 無制限）")
    ap.add_argument("--max-games", type=float, default=0, help="通算の対局数の上限（0 = 無制限）。保存して止める")
    ap.add_argument("--max-updates", type=int, default=0, help="通算の更新回数の上限（0 = 無制限）")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="", help="cuda / cpu（既定は GPU があれば cuda）")
    ap.add_argument("--torch-threads", type=int, default=0, help="PyTorch の CPU スレッド数（0 = 既定）。別の学習と同時に回すときに絞る")
    add_args(ap)
    args = ap.parse_args()

    t_start = time.time()
    sc.load_bundle(str((args.core / "data" / "bundle.json").resolve()))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    torch.backends.cuda.matmul.allow_tf32 = True  # L4（Ada）の TF32 で行列積を速く（精度は学習に十分）
    torch.backends.cudnn.allow_tf32 = True
    args.ckpt.mkdir(parents=True, exist_ok=True)
    (args.ckpt / "pool").mkdir(exist_ok=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    decks = Decks(args.decks, args.my_deck, args.deck_weighting, args.deck_temp, rng, args.my_decks, args.my_deck_file)
    if args.my_boost:
        boost = {int(k): float(v) for k, v in (x.split(":") for x in args.my_boost.split(","))}
        decks.my_weights = [w * boost.get(d[1], 1.0) for w, d in zip(decks.my_weights, decks.my_pool)]
    if args.class_boost:
        print(f"相手デッキのクラスの割合（--class-boost {args.class_boost}）: {apply_class_boost(decks, args.class_boost)}", flush=True)

    # ---- 開始点（再開 or BC）
    last, prev = args.ckpt / "last.pt", args.ckpt / "last_prev.pt"
    state = None
    for f in (last, prev):  # last.pt が無いか壊れていたら（保存の途中で切れたとき）、1 つ前の保存から続ける
        if state is None and f.exists():
            try:
                state = torch.load(f, map_location="cpu", weights_only=False)
            except Exception as e:
                print(f"※ {f.name} が読めませんでした（{type(e).__name__}）", flush=True)
    if state is None and (last.exists() or prev.exists()):
        raise SystemExit("last.pt も last_prev.pt も読めません。始めからやり直すと学習が消えるので止めます")
    if state is not None:
        hidden, hidden2 = state["hidden"], state["hidden2"]
        print(f"前回の保存から再開: 更新 {state['update']:,} 回目、対局 {state['games']:,}", flush=True)
    else:
        if not args.init:
            raise SystemExit("--init に BC の best.pt を指定してください（再開なら --ckpt に last.pt が必要）")
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        hidden, hidden2 = ck["args"]["hidden"], ck["args"]["hidden2"]
    src = state or ck
    if src.get("arch") == "card":
        net = card_net().load_card({"args": src.get("net_args") or src["args"], "model": src["model"]}).to(device)
    else:
        net = BCNet(hidden, hidden2).to(device)
    if state:
        net.load_state_dict(state["model"])
    else:
        net.load_state_dict(ck["model"])
        anchor_src = args.anchor or args.init
        anchor_net = load_net(anchor_src, "cpu") if args.anchor else net
        ah, ah2 = (anchor_net.body[0].out_features, anchor_net.body[2].out_features)
        atomic_save(policy_ckpt(anchor_net, ah, ah2, {"update": 0, "source": str(anchor_src)}), args.ckpt / "pool" / "u0000000.pt")
        atomic_save(policy_ckpt(anchor_net, ah, ah2, {"source": str(anchor_src)}), args.ckpt / "anchor.pt")  # 定点評価の基準（BC）
        if ck.get("update"):
            atomic_save(policy_ckpt(net, hidden, hidden2, {"update": ck["update"]}), args.ckpt / "pool" / f"u{ck['update']:07d}.pt")
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    update = games_total = samples_total = opt_steps = 0
    best = -1.0
    if not state and ck.get("update"):  # PPO の途中（policy_latest.pt）から: 回数を引き継ぐ
        update, games_total = int(ck["update"]), int(ck.get("games", 0))
        print(f"{args.init} から続けます: 更新 {update:,} 回目・対局 {games_total:,}（最適化の状態は新しく作り、ウォームアップし直す）", flush=True)
    if state:
        opt.load_state_dict(state["opt"])
        update, games_total, samples_total, opt_steps, best = state["update"], state["games"], state["samples"], state["opt_steps"], state["best"]
        rng.setstate(state["rng"])
    # 段階6の部品（隠れた情報を見る価値ネット・脅威の予測）。最適化は方策と別（古い last.pt からも続けられるように）
    plus = Plus(net, args).to(device) if plus_enabled(args) else None
    opt_plus = torch.optim.AdamW(plus.parameters(), lr=args.lr, weight_decay=1e-4) if plus is not None else None
    if plus is not None and state and state.get("plus"):
        plus.load_state_dict(state["plus"], strict=False)
        opt_plus.load_state_dict(state["opt_plus"])
        plus.warm_done = state.get("plus_warm", 10 ** 9)
    if plus is not None and plus.warming():
        print(f"隠れた情報を見る価値ネットを新しく作りました。はじめの {args.critic_warmup} 更新は方策を動かさず価値だけ学びます", flush=True)
    pfsp = Pfsp(args.pfsp, rng, state.get("pfsp") if state else None)
    anchor = load_net(args.ckpt / "anchor.pt", device).eval()
    n_params = sum(p.numel() for p in net.parameters())
    print(f"device={device}｜方策 {hidden}/{hidden2}（{n_params / 1e6:.1f}M パラメータ）｜自分のデッキ {decks.my_label()}｜"
          f"相手デッキ {len(decks.pool)} 種、多い順: {decks.describe()}", flush=True)

    def pool_files():
        return sorted((args.ckpt / "pool").glob("u*.pt"))

    def pick_past():
        if args.fixed_opp:
            return load_net(args.fixed_opp, device).eval(), args.fixed_opp.stem
        f = pfsp.pick(pool_files())
        return load_net(f, device).eval(), f.stem

    ref_net = load_net(args.ref, device).eval() if args.ref and args.ref_coef > 0 else None
    ref_old = load_net(args.ref_old, device).eval() if args.ref_old and args.ref_old_coef > 0 else None
    past_net, past_name = pick_past()
    n_rule = int(args.envs * args.rule_frac) // 2 * 2
    arena = Arena(args.envs - n_rule, args.threads, decks, args.past_frac, args.seed + update, rng, args.second_frac)
    if n_rule:
        for p in (HERE, HERE.parent / "stage11"):
            if (p / "rule_arena.py").exists():
                sys.path.insert(0, str(p))
                break
        from rule_arena import MixedArena, RuleArena
        if not (args.rule_decks and args.my_decks):
            raise SystemExit("--rule-frac には --rule-decks と --my-decks が要ります")
        arena = MixedArena(arena, RuleArena(n_rule, args.rule_workers, (args.core / "data" / "bundle.json").resolve(), args.my_decks, args.rule_decks, args.seed + update))
    past_slots = torch.from_numpy(arena.past).to(device)
    gen = torch.Generator(device=device).manual_seed(args.seed + update)
    N, T = args.envs, args.horizon
    print(f"同時対戦 {N:,}（うち過去の自分と {int(arena.past.sum()):,}・ルールBot と {n_rule:,}）× {T} 手 = {N * T:,} サンプル/更新｜threads={arena.env.threads}", flush=True)

    # ロールアウトの置き場（GPU）
    b_obs = torch.zeros(T, N, OBS, dtype=torch.uint8, device=device)
    b_mask = torch.zeros(T, N, A, dtype=torch.bool, device=device)
    b_act = torch.zeros(T, N, dtype=torch.long, device=device)
    b_logp = torch.zeros(T, N, device=device)
    b_val = torch.zeros(T, N, device=device)  # GAE に使う価値（隠れた情報を見る価値ネットがあればその値）
    b_pval = torch.zeros(T, N, device=device)  # 公開の価値ヘッド（ONNX に出るほう）
    b_orc = torch.zeros(T, N, sc.ORACLE_V4_SIZE, dtype=torch.uint8, device=device) if plus is not None else None
    b_dp = torch.zeros(T, N, dtype=torch.long, device=device)
    b_learn = torch.zeros(T, N, dtype=torch.bool, device=device)
    b_vonly = torch.zeros(T, N, dtype=torch.bool, device=device)  # 価値だけ学ぶ局面（--opp-value）
    b_old = torch.zeros(T, N, dtype=torch.bool, device=device)  # いままでのデッキの手番か（--ref-old）
    b_rew = torch.zeros(T, N, device=device)
    b_done = torch.zeros(T, N, device=device)
    stepper = ThreadPoolExecutor(1)
    counts = {"games": 0}
    log_turn = [[0.0, 0], [0.0, 0]]  # vs_turn の、前の表示からの合計
    vs_turn = [[0.0, 0], [0.0, 0]]  # 同じ局の [先攻の [勝, 局], 後攻の [勝, 局]]（ログ用）
    vs_rule, log_rule = [[0.0, 0], [0.0, 0]], [[0.0, 0], [0.0, 0]]  # ルールBot との [先攻の [勝, 局], 後攻の [勝, 局]]
    vs_past = {"w": 0.0, "n": 0}  # 過去の自分との局の結果（PFSP 用）

    hist_f = open(args.ckpt / "history.jsonl", "a")
    deadline = t_start + args.max_minutes * 60 if args.max_minutes > 0 else None
    t_log, games_log, samples_log = time.time(), 0, 0
    ep_stats = {"seat0_wins": 0, "seat1_wins": 0, "draws": 0, "turns": []}
    stop_reason = None

    def save_all(final: bool = False) -> None:
        card = {"arch": "card", "net_args": card_net().card_args(net)} if hasattr(net, "mix") else {}
        atomic_save({**card, "model": net.state_dict(), "opt": opt.state_dict(), "update": update, "games": games_total, "samples": samples_total,
                     "opt_steps": opt_steps, "best": best, "rng": rng.getstate(), "hidden": hidden, "hidden2": hidden2,
                     "plus": plus.state_dict() if plus is not None else None, "opt_plus": opt_plus.state_dict() if plus is not None else None,
                     "plus_warm": plus.warm_done if plus is not None else 0, "pfsp": pfsp.stats,
                     "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}, last, prev)
        atomic_save(policy_ckpt(net, hidden, hidden2, {"update": update, "games": games_total}), args.ckpt / "policy_latest.pt")
        hist_f.flush()
        with open(args.ckpt / "progress.jsonl", "a") as f:  # 保存できた所までの通算（history.jsonl には、保存前に切れた分も残る）
            f.write(json.dumps({"games": games_total, "update": update, "time": time.time()}) + "\n")
        if final:
            for src, name in (("policy_latest.pt", "ppo_policy.onnx"), ("policy_best.pt", "ppo_policy_best.onnx")):
                if (args.ckpt / src).exists():
                    try:
                        export_onnx(load_net(args.ckpt / src, "cpu"), args.ckpt / name)
                    except Exception as e:  # onnx が入っていない環境でも学習の結果（.pt）は残す
                        print(f"※ {name} を書き出せませんでした（{type(e).__name__}: {e}）。{src} は保存済みです", flush=True)
            (args.ckpt / "ppo_policy.json").write_text(json.dumps({
                "obs": "swb-core obs_v4 uint8[1792] as float32 0-255", "actions": A, "hidden": [hidden, hidden2],
                "update": update, "games": games_total, "my_deck": decks.my_label(), "best_eval": best}, ensure_ascii=False, indent=1))

    while True:
        if deadline is not None and time.time() >= deadline:
            stop_reason = f"--max-minutes（{args.max_minutes:g} 分）に達した"
            break
        if args.max_games and games_total >= args.max_games:
            stop_reason = f"--max-games（{args.max_games:,.0f} 局）に達した"
            break
        if args.max_updates and update >= args.max_updates:
            stop_reason = f"--max-updates（{args.max_updates:,}）に達した"
            break
        t0 = time.time()
        net.eval()
        # ---------------- ロールアウト
        # スロットを前半・後半に分け、片方の対局（CPU）を進めている間にもう片方の推論（GPU）をする。
        with torch.no_grad():
            H = N // 2 if args.pipeline else N
            halves = [(0, H), (H, N)] if args.pipeline else [(0, N)]

            def infer(lo: int, hi: int):
                obs_np, mask_np = arena.views()
                o = torch.from_numpy(obs_np[lo:hi]).to(device, non_blocking=True)
                m = torch.from_numpy(mask_np[lo:hi]).to(device, non_blocking=True).bool()
                dp = torch.from_numpy(arena.dp[lo:hi].astype(np.int64)).to(device)
                seat = torch.from_numpy(arena.my_seat[lo:hi]).to(device)
                logits, v = net(o.float())
                pv = v
                orc = None
                if plus is not None:
                    orc = torch.from_numpy(arena.orc.reshape(arena.n, ORC)[lo:hi]).to(device, non_blocking=True)
                    v = plus.gae_value(v, o, orc)
                lg = masked(logits, m)
                a = sample(lg, gen)
                # 過去の自分の手番は過去のネットで打つ（その手は学習しない）
                opp_turn = past_slots[lo:hi] & (dp != seat)
                if opp_turn.any():
                    idx = opp_turn.nonzero().squeeze(1)
                    a[idx] = sample(masked(past_net(o[idx].float())[0], m[idx]), gen)
                learn = ~opp_turn & (m.sum(1) > 1)  # 合法手が1つしかない局面は学習しない
                if args.learn == "mine":
                    learn &= dp == seat
                logp = torch.log_softmax(lg, 1).gather(1, a[:, None]).squeeze(1)
                return {"o": o, "m": m, "a": a, "v": v, "pv": pv, "orc": orc, "dp": dp, "learn": learn, "vonly": opp_turn, "logp": logp,
                        "old": torch.from_numpy(arena.old_turn(lo, hi)).to(device) if ref_old is not None else False,
                        "a_np": a.cpu().numpy(), "acting": arena.dp[lo:hi].astype(np.int64)}

            def record(t: int, lo: int, hi: int, r: dict) -> None:
                b_obs[t, lo:hi], b_mask[t, lo:hi], b_act[t, lo:hi] = r["o"], r["m"], r["a"]
                b_val[t, lo:hi], b_dp[t, lo:hi], b_learn[t, lo:hi], b_logp[t, lo:hi] = r["v"], r["dp"], r["learn"], r["logp"]
                b_pval[t, lo:hi] = r["pv"]
                b_vonly[t, lo:hi] = r["vonly"]
                b_old[t, lo:hi] = r["old"]
                if b_orc is not None:
                    b_orc[t, lo:hi] = r["orc"]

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
                        if n_rule and arena.is_rule[i]:
                            start, was_second = arena.ended_second
                            side = vs_rule[int(was_second[i - start])]
                            side[0] += 0.5 if r == 0 else float(r > 0)
                            side[1] += 1
                        if arena.past[i]:  # 過去の自分との局: 学習中の自分（my_seat）が勝ったか
                            vs_past["n"] += 1
                            w = 0.5 if r == 0 else float(winner == arena.my_seat[i])
                            vs_past["w"] += w
                            vs_turn[int(arena.second[i])][0] += w
                            vs_turn[int(arena.second[i])][1] += 1
                    turns = arena.turns() if n_rule else arena.env.terminal_turns()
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
                    more = t + 1 < T or nk > k  # この後にまだ打つ手があるか
                    if len(halves) > 1 and more:
                        pending[nk] = infer(*halves[nk])  # 対局を進めている間に、もう片方を推論する
                    fut.result()
                    after_step(t, lo, hi, cur["acting"])
                    if len(halves) == 1 and more:
                        pending[nk] = infer(*halves[nk])
            obs_np, _ = arena.views()
            o_next = torch.from_numpy(obs_np).to(device)
            v_next = net(o_next.float())[1]
            if plus is not None:
                v_next = plus.gae_value(v_next, o_next, torch.from_numpy(arena.orc.reshape(arena.n, ORC)).to(device))
            dp_next = torch.from_numpy(arena.dp.astype(np.int64)).to(device)
            games_total += counts["games"]
            games_log += counts["games"]
            counts["games"] = 0

            # ---------------- GAE（ゼロ和なので、次の手番が相手なら相手の価値の符号を反転してつなぐ）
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
            upgo = upgo_advantage(b_rew, b_done, b_val, b_dp, v_next, dp_next, args.gamma) if args.upgo > 0 else None
        t_roll = time.time() - t0
        warming = plus is not None and plus.warming()

        # ---------------- PPO 更新
        net.train()
        f_learn = b_learn.reshape(-1)
        sel = (f_learn | b_vonly.reshape(-1) if args.opp_value else f_learn).nonzero().squeeze(1)
        n_s = len(sel)
        f_obs, f_mask, f_act = b_obs.reshape(-1, OBS), b_mask.reshape(-1, A), b_act.reshape(-1)
        f_logp, f_adv, f_ret, f_val = b_logp.reshape(-1), adv.reshape(-1), ret.reshape(-1), b_val.reshape(-1)
        f_orc = b_orc.reshape(-1, b_orc.shape[-1]) if b_orc is not None else None
        f_upgo = upgo.reshape(-1) if upgo is not None else None
        rest = max(0.0, 1.0 - (games_total / args.anneal_games if args.anneal_games else update / max(1, args.ent_anneal)))  # 1 → 0
        ent_coef = args.ent_end + (args.ent_start - args.ent_end) * rest
        lr_now = args.lr_end + (args.lr - args.lr_end) * rest if args.anneal_games and args.lr_end else args.lr
        stats = {"pg": 0.0, "vf": 0.0, "ent": 0.0, "kl": 0.0, "clipfrac": 0.0, "vf_oracle": 0.0, "threat": 0.0, "upgo": 0.0, "kl_ref": 0.0, "kl_old": 0.0}
        n_mb = 0
        for _ in range(args.epochs):
            perm = sel[torch.randperm(n_s, device=device)]
            for s in range(0, n_s, args.minibatch):
                idx = perm[s:s + args.minibatch]
                if len(idx) < args.minibatch // 4:
                    continue
                logits, v = net(f_obs[idx].float())
                # 方策の項は自分で選んだ手だけ。--opp-value の局面は下の価値の項にだけ入る
                pi = f_learn[idx]
                p_idx = idx[pi]
                if len(p_idx) < 2:
                    continue
                lp_all = torch.log_softmax(masked(logits[pi], f_mask[p_idx]), 1)
                lp = lp_all.gather(1, f_act[p_idx][:, None]).squeeze(1)
                ratio = torch.exp(lp - f_logp[p_idx])
                a_mb = f_adv[p_idx]
                a_mb = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)
                pg = -torch.min(ratio * a_mb, ratio.clamp(1 - args.clip, 1 + args.clip) * a_mb).mean()
                if f_upgo is not None:
                    u_mb = f_upgo[p_idx]
                    u_mb = (u_mb - u_mb.mean()) / (u_mb.std() + 1e-8)
                    pu = -torch.min(ratio * u_mb, ratio.clamp(1 - args.clip, 1 + args.clip) * u_mb).mean()
                    pg = pg + args.upgo * pu
                    stats["upgo"] += pu.item()
                if plus is not None:
                    vf, extra, pst = plus.losses(v, f_obs[idx], f_orc[idx], f_ret[idx])
                    for k, x in pst.items():
                        stats[k] += x
                else:
                    vf, extra = F.mse_loss(v, f_ret[idx]), 0.0
                p_all = lp_all.exp()
                ent = -(p_all * lp_all.clamp(min=-30)).sum(1).mean()
                loss = args.vf_coef * vf + extra
                if ref_net is not None and not warming:
                    with torch.no_grad():
                        ref_lp = torch.log_softmax(masked(ref_net(f_obs[p_idx].float())[0], f_mask[p_idx]), 1)
                    kl_ref = (ref_lp.exp() * (ref_lp - lp_all).clamp(min=-30, max=30)).sum(1).mean()
                    loss = loss + args.ref_coef * kl_ref
                    stats["kl_ref"] += kl_ref.item()
                if ref_old is not None and not warming:
                    k_old = b_old.reshape(-1)[p_idx].nonzero().squeeze(1)
                    if len(k_old):
                        o_idx = p_idx[k_old]
                        with torch.no_grad():
                            ref_lp = torch.log_softmax(masked(ref_old(f_obs[o_idx].float())[0], f_mask[o_idx]), 1)
                        kl_old = (ref_lp.exp() * (ref_lp - lp_all[k_old]).clamp(min=-30, max=30)).sum(1)
                        loss = loss + args.ref_old_coef * kl_old.sum() / len(p_idx)
                        stats["kl_old"] += kl_old.mean().item()
                if not warming:  # 価値ネットのウォームアップ中は方策を動かさない
                    loss = loss + pg - ent_coef * ent
                for g in opt.param_groups:
                    g["lr"] = lr_now * min(1.0, (opt_steps + 1) / max(1, args.warmup))
                opt.zero_grad(set_to_none=True)
                if opt_plus is not None:
                    opt_plus.zero_grad(set_to_none=True)
                loss.backward()
                if not warming:  # ウォームアップ中は方策ネット（公開の価値ヘッドも）を動かさず、足した部品だけ学ぶ
                    torch.nn.utils.clip_grad_norm_(net.parameters(), args.max_grad_norm)
                    opt.step()
                if opt_plus is not None:
                    torch.nn.utils.clip_grad_norm_(plus.parameters(), args.max_grad_norm)
                    opt_plus.step()
                opt_steps += 0 if warming else 1
                with torch.no_grad():
                    stats["pg"] += pg.item(); stats["vf"] += vf.item(); stats["ent"] += ent.item()
                    stats["kl"] += ((ratio - 1) - torch.log(ratio)).mean().item()
                    stats["clipfrac"] += ((ratio - 1).abs() > args.clip).float().mean().item()
                n_mb += 1
        if warming:
            plus.warm_done += 1
        else:
            update += 1
        samples_total += n_s
        samples_log += n_s
        with torch.no_grad():
            y, p = f_ret[sel], f_val[sel]
            ev = (1 - (y - p).var() / (y.var() + 1e-8)).item()
            pp = b_pval.reshape(-1)[sel]
            ev_pub = (1 - (y - pp).var() / (y.var() + 1e-8)).item()  # 公開の価値ヘッド（ランクマの探索が使うほう）
        if vs_past["n"]:
            pfsp.record(past_name, vs_past["w"], vs_past["n"])
            vs_past["w"], vs_past["n"] = 0.0, 0
        row = {"update": update, "games": games_total, "samples": samples_total, "learn_samples": n_s, "warmup": warming,
               **{k: v / max(1, n_mb) for k, v in stats.items()}, "explained_var": ev, "explained_var_public": ev_pub, "ent_coef": ent_coef,
               "lr": opt.param_groups[0]["lr"], "rollout_s": round(t_roll, 2), "update_s": round(time.time() - t0 - t_roll, 2),
               "past": past_name, "vs_past_turn": vs_turn, "vs_rule_turn": vs_rule, "time": time.time()}
        for k in (0, 1):
            log_turn[k][0] += vs_turn[k][0]; log_turn[k][1] += vs_turn[k][1]
            log_rule[k][0] += vs_rule[k][0]; log_rule[k][1] += vs_rule[k][1]
        vs_turn = [[0.0, 0], [0.0, 0]]
        vs_rule = [[0.0, 0], [0.0, 0]]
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

        # ---------------- 表示
        if update % args.log_every == 0:
            dt = time.time() - t_log
            fin = ep_stats["seat0_wins"] + ep_stats["seat1_wins"] + ep_stats["draws"]
            s0 = ep_stats["seat0_wins"] / fin if fin else float("nan")
            mt = float(np.mean(ep_stats["turns"])) if ep_stats["turns"] else float("nan")
            vt = "・".join(f"{n} {w / g:.1%}（{g:,} 局）" for n, (w, g) in zip(("先攻", "後攻"), log_turn) if g)
            vt = f"｜{'固定の相手' if args.fixed_opp else '過去の自分'}に {vt}" if vt else ""
            log_turn = [[0.0, 0], [0.0, 0]]
            rt = "・".join(f"{n} {w / g:.1%}（{g:,} 局）" for n, (w, g) in zip(("先攻", "後攻"), log_rule) if g)
            vt += f"｜ルールBotに {rt}" if rt else ""
            log_rule = [[0.0, 0], [0.0, 0]]
            if ref_old is not None:
                extra_log += f"｜いままでのデッキの打ち方のずれ {row['kl_old']:.4f}"
            left = f"｜止めるまで {hm(deadline - time.time())}" if deadline else ""
            if args.anneal_games and games_log:
                left += f"｜{args.anneal_games / 1e6:g}M 局まで {hm((args.anneal_games - games_total) * dt / games_log)}"
            print(f"[{jst()}] 更新 {update:,}｜通算 {games_total / 1e6:.2f}M 局・{samples_total / 1e6:.1f}M 判断｜"
                  f"{games_log / dt:,.0f} 局/秒｜席0の勝率 {s0:.1%}・平均 {mt:.1f} ターン{vt}｜"
                  f"エントロピー {row['ent']:.3f}・KL {row['kl']:.4f}・clip {row['clipfrac']:.2f}・価値の説明率 {ev:.2f}"
                  f"{extra_log}{left}", flush=True)
            t_log, games_log, samples_log = time.time(), 0, 0
            ep_stats = {"seat0_wins": 0, "seat1_wins": 0, "draws": 0, "turns": []}

        # ---------------- 相手プール
        if update % args.snapshot_every == 0:
            atomic_save(policy_ckpt(net, hidden, hidden2, {"update": update}), args.ckpt / "pool" / f"u{update:07d}.pt")
            files = pool_files()
            # 古いものから間引く。ただし BC（u0000000）は残す
            while len(files) > args.pool_max:
                files[1].unlink()
                files = pool_files()
        if update % args.opp_refresh == 0:
            past_net, past_name = pick_past()

        # ---------------- 定点評価（BC・少し前の自分・ランダム、Greedy、席は半々）
        if update % args.eval_every == 0:
            net.eval()
            te = time.time()
            res = {"update": update, "games": games_total}
            res["vs_bc"] = head_to_head(net, anchor, decks, args.eval_games, args.threads, 777, device)
            files = pool_files()
            older = [f for f in files if int(f.stem[1:]) <= update - 4 * args.snapshot_every]
            if older:
                res["vs_past_name"] = older[-1].stem
                res["vs_past"] = head_to_head(net, load_net(older[-1], device).eval(), decks, args.eval_games, args.threads, 778, device)
            res["vs_random"] = head_to_head(net, None, decks, max(64, args.eval_games // 4), args.threads, 779, device)
            score = res["vs_bc"]["win_rate"] or 0.0
            res["best"] = score > best
            if score > best:
                best = score
                atomic_save(policy_ckpt(net, hidden, hidden2, {"update": update, "games": games_total, "eval": res}), args.ckpt / "policy_best.pt")
            res["seconds"] = round(time.time() - te, 1)
            with open(args.ckpt / "eval.jsonl", "a") as f:
                f.write(json.dumps(res) + "\n")
            vp = f"・{res['vs_past_name']} に {res['vs_past']['win_rate']:.1%}" if "vs_past" in res else ""
            print(f"[{jst()}] 定点評価（更新 {update:,}）: BC に {res['vs_bc']['win_rate']:.1%}"
                  f"（席0 {res['vs_bc']['seat0']:.1%}・席1 {res['vs_bc']['seat1']:.1%}）{vp}・ランダムに {res['vs_random']['win_rate']:.1%}"
                  f"{'（最高を更新、policy_best.pt に保存）' if res['best'] else ''}｜{res['seconds']} 秒", flush=True)

        if update % args.save_every == 0:
            save_all()

    save_all(final=True)
    if n_rule:
        arena.rule.close()
    hist_f.close()
    el = time.time() - t_start
    print(f"{stop_reason}ので保存して止めました。今回 {hm(el)}、通算 更新 {update:,} 回・{games_total:,} 局。"
          f"同じコマンドで続きから再開します。ONNX: {args.ckpt / 'ppo_policy.onnx'}", flush=True)


if __name__ == "__main__":
    main()