"""段階6: PPO に足す部品（全結合の stage3/train_ppo.py と Transformer の stage5/train_ppo_tf.py で共通）。

調査（Kaggle 上位・カードゲーム AI）から入れたもの:
- 隠れた情報を見る価値ネット（PerfectDou の oracle critic）: swb-core が毎手出す oracle_v4（相手の手札・デッキ・次ターンの脅威）を
  観察と一緒に読む別の小さなネット。GAE の価値はこれを使う。方策ネットと ONNX は変わらない。
- 公開の価値ヘッドへの蒸留: ランクマの Bot は探索の葉の評価に ONNX の価値出力を使うので、公開の価値ヘッドは
  「実際の勝敗（λ リターン）」と「隠れた情報を見る価値ネットの答え」を混ぜた目標で学ぶ（ぶれが小さい）。
- 脅威の予測（補助ヘッド）: 価値ヘッドの手前の特徴から、相手の次ターンの疾走打点・出せる枚数などを当てさせる。
  答えは oracle_v4 の threat 欄。胴体が「次のターンに落とされる危なさ」を表現として持つようにする。
- UPGO（Lux AI 2021 の上位・HandyRL）: 「平均よりよかった手」の続きをたどる楽観的なリターンで、方策の項を足す。
- PFSP（AlphaStar）: 過去の自分を一様ではなく、勝ちにくい相手ほど多く引く。
- クラスの重み: 苦手なクラスの相手デッキを多めに配る（例: ナイトメアのミラー）。
"""
from __future__ import annotations

import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

OBS, ORC = 1792, 256
THREAT = 170  # oracle_v4 の threat 欄の位置（swb-core 2.1.0rc3 の obs_v4_schema_json）
# 予測させる欄と、割る数（0〜1 くらいにそろえる）
THREAT_FIELDS = (("playable_next_turn", 0, 9), ("storm_atk_next_turn", 1, 20), ("ward_count_next_turn", 2, 5),
                 ("total_hand_atk", 5, 40), ("hand_followers", 6, 9), ("hand_spells", 7, 9))


class OracleCritic(nn.Module):
    """観察（1,792 B）＋ oracle_v4（256 B）→ 手番側から見た価値（-1〜1）。学習のときだけ使う。"""

    def __init__(self, hidden: int = 1024, hidden2: int = 512, obs: int = OBS):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs + ORC, hidden), nn.ReLU(), nn.Linear(hidden, hidden2), nn.ReLU(), nn.Linear(hidden2, 1))

    def forward(self, obs: torch.Tensor, orc: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs.float(), orc.float()], 1) / 255.0
        return torch.tanh(self.net(x)).squeeze(-1)


def threat_target(orc: torch.Tensor) -> torch.Tensor:
    cols = [THREAT + off for _, off, _ in THREAT_FIELDS]
    scale = torch.tensor([s for *_, s in THREAT_FIELDS], device=orc.device, dtype=torch.float32)
    return (orc[:, cols].float() / scale).clamp(max=1.5)


class Plus(nn.Module):
    """方策ネット（BCNet か TfNet）に足す学習用の部品一式。net.value の入力をフックで拾って補助ヘッドに使う。"""

    def __init__(self, net: nn.Module, args):
        super().__init__()
        self.a = args
        self.critic = OracleCritic() if args.oracle_critic else None
        self.aux = None
        self._feat = None
        if args.threat_aux > 0:
            first = net.value[0] if isinstance(net.value, nn.Sequential) else net.value  # BCNet は Linear、TfNet は Sequential
            dim = first.in_features
            self.aux = nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Linear(256, len(THREAT_FIELDS)))
            net.value.register_forward_hook(self._grab)
        self.warm_done = 0  # 価値ネットのウォームアップを終えた更新回数

    def _grab(self, mod, inp, out):
        self._feat = inp[0]

    # ---- ロールアウト
    @torch.no_grad()
    def gae_value(self, v_public: torch.Tensor, obs: torch.Tensor, orc: torch.Tensor) -> torch.Tensor:
        """GAE に使う価値。隠れた情報を見る価値ネットがあればそれ、無ければ公開の価値。"""
        if self.critic is None:
            return v_public
        return torch.cat([self.critic(obs[s:s + 8192], orc[s:s + 8192]) for s in range(0, len(obs), 8192)])

    def warming(self) -> bool:
        return self.critic is not None and self.warm_done < self.a.critic_warmup

    # ---- 損失
    def losses(self, v_public: torch.Tensor, obs: torch.Tensor, orc: torch.Tensor, ret: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """(公開の価値の損失, 足す損失, 記録) を返す。net の forward の直後に呼ぶ（補助ヘッドがフックの特徴を使う）。"""
        st = {}
        extra = torch.zeros((), device=v_public.device)
        target = ret
        if self.critic is not None:
            vc = self.critic(obs, orc)
            lc = F.mse_loss(vc, ret)
            extra = extra + self.a.vf_coef * lc
            st["vf_oracle"] = lc.item()
            d = self.a.value_distill
            target = (1 - d) * ret + d * vc.detach()
        vf = F.mse_loss(v_public.float(), target)
        if self.aux is not None and self._feat is not None:
            pred = self.aux(self._feat.float())
            la = F.mse_loss(pred, threat_target(orc))
            extra = extra + self.a.threat_aux * la
            st["threat"] = la.item()
        self._feat = None
        return vf, extra, st


@torch.no_grad()
def upgo_advantage(rew, done, val, dp, v_next, dp_next, gamma: float) -> torch.Tensor:
    """UPGO のアドバンテージ（手番が入れ替わるゼロ和に合わせて、次の手番が相手なら符号を反転）。[T, N]。

    G_t = r_t + γ·s·(G_{t+1}  … t+1 の手が平均以上（1 手 TD 誤差 ≥ 0）のとき
                    V_{t+1}  … それ以外)
    """
    T = rew.shape[0]
    G = torch.zeros_like(val)
    nxt = v_next
    for t in reversed(range(T)):
        ndp = dp_next if t == T - 1 else dp[t + 1]
        sign = torch.where(ndp == dp[t], 1.0, -1.0)
        nonterm = 1.0 - done[t]
        G[t] = rew[t] + gamma * sign * nonterm * nxt
        if t > 0:
            # t の手の 1 手 TD 誤差。≥ 0 なら t-1 からは G_t をたどる、そうでなければ V_t で打ち切る
            nv = v_next if t == T - 1 else val[t + 1]
            td = rew[t] + gamma * sign * nonterm * nv - val[t]
            nxt = torch.where(td >= 0, G[t], val[t])
    return G - val


class Pfsp:
    """過去の自分の選び方（AlphaStar の PFSP）。勝率 p の相手を (1-p)^power の重みで引く。勝率は指数移動平均で覚える。"""

    def __init__(self, power: float, rng: random.Random, state: dict | None = None):
        self.power, self.rng = power, rng
        self.stats: dict[str, list[float]] = dict(state or {})  # 名前 → [勝率, 局数]

    def pick(self, files: list[Path]) -> Path:
        if self.power <= 0:
            return self.rng.choice(files)
        w = []
        for f in files:
            p, n = self.stats.get(f.stem, [0.5, 0])
            p = (p * n + 0.5 * 4) / (n + 4)  # 局数が少ないうちは 0.5 に寄せる
            w.append(max(1e-3, (1 - p) ** self.power))
        return self.rng.choices(files, w)[0]

    def record(self, name: str, wins: float, games: int) -> None:
        if games <= 0:
            return
        p, n = self.stats.get(name, [0.5, 0])
        keep = min(n, 2000)  # 古い結果は薄める（相手プールの自分は変わらないが、学習中の自分は強くなる）
        self.stats[name] = [(p * keep + wins) / (keep + games), keep + games]

    def describe(self, k: int = 3) -> str:
        top = sorted(self.stats.items(), key=lambda x: x[1][0])[:k]
        return "、".join(f"{n} {v[0]:.0%}" for n, v in top)


def apply_class_boost(decks, spec: str) -> str:
    """'5:2,1:1.5' → クラス 5 の重みを 2 倍・クラス 1 を 1.5 倍にして正規化。decks は Decks（pool と weights を持つ）。"""
    if not spec:
        return ""
    mult = {}
    for kv in spec.split(","):
        k, v = kv.split(":")
        for c in k.split("|"):
            mult[int(c)] = float(v)
    w = [x * mult.get(d[1], 1.0) for x, d in zip(decks.weights, decks.pool)]
    s = sum(w)
    decks.weights = [x / s for x in w]
    per = {}
    for d, x in zip(decks.pool, decks.weights):
        per[d[3]] = per.get(d[3], 0) + x
    return "、".join(f"{k} {v:.0%}" for k, v in sorted(per.items(), key=lambda x: -x[1]))


def add_args(ap) -> None:
    g = ap.add_argument_group("段階6の部品（stage6/plus.py）")
    g.add_argument("--oracle-critic", type=int, default=0, help="1 = 隠れた情報（oracle_v4）を見る価値ネットで GAE を計算する")
    g.add_argument("--value-distill", type=float, default=0.5, help="公開の価値ヘッドの目標に、隠れた情報を見る価値ネットの答えを混ぜる割合")
    g.add_argument("--critic-warmup", type=int, default=20, help="価値ネットを新しく作ったとき、この更新回数は方策を動かさず価値だけ学ぶ")
    g.add_argument("--threat-aux", type=float, default=0.0, help="相手の次ターンの脅威を当てる補助ヘッドの係数（0 = 使わない）")
    g.add_argument("--upgo", type=float, default=0.0, help="UPGO の方策の項の係数（0 = 使わない）")
    g.add_argument("--pfsp", type=float, default=0.0, help="過去の自分を (1-勝率)^この値 の重みで引く（0 = 一様）")
    g.add_argument("--class-boost", default="", help="相手デッキのクラスの重みを掛ける。例 '5:2'（ナイトメア 2 倍）。クラス番号は data/*.json の class_id")


def plus_enabled(args) -> bool:
    return bool(args.oracle_critic or args.threat_aux > 0)