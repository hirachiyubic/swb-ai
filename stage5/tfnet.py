"""段階5: Transformer の方策・価値ネット（swb-core の公開観察 obs_v4 1,792 バイト → 112 行動ロジット＋価値）。

段階2〜3の BCNet（全結合）は 1,792 バイトを 0〜1 の数 1,792 個として読んでいたので、
2 バイトで書かれたカード番号（0〜4096）の意味をつかみにくかった。ここでは観察を「もの」ごとのトークンに分ける。

    CLS、全体（globals 92 B）、その他（履歴マスク＋末尾の小さい欄 176 B）、
    手札 9、相手の分かっている手札 9、相手のサーチ条件 6、盤面 10（自分 5・相手 5）、紋章 10、信仰 8、選択肢 16、
    履歴（自分・相手それぞれ新しい順に --hist-per-side 件）、
    墓地・消滅・破壊されたフォロワー・破壊されたアミュレット・場に出たフォロワーを自分・相手ごとにまとめたもの 10、デッキ 1

カード番号は埋め込み表（4,097 行）で引き、残りのバイトは「値/255・min(値,10)/10・8 ビット」の 10 個に広げて線形変換する。
エンコーダ（Transformer）でトークン同士を見比べたあと、112 個の行動それぞれに「問い」を作る：
行動の番号の埋め込み＋行動欄（コスト・フラグ）＋その行動が指すトークン（手札 i を出す → 手札 i、j で k を攻撃 → 盤面 j と盤面 k）。
問いはデコーダ 1 層で盤面全体を見直し、1 つの数（ロジット）になる。価値は CLS から出す。

入出力は BCNet と同じ（obs float32[N,1792] 0〜255 → logits[N,112], value[N]）なので、
train_ppo.py の定点評価・eval_ppo.py・C# の ArenaPolicyBot（ONNX）でそのまま使える。
"""
from __future__ import annotations

import warnings
from pathlib import Path

import torch
import torch.nn as nn

OBS = 1792
A = 112
VOCAB = 4097
F_PER_BYTE = 10

# (名前, オフセット, スロット数, 1 スロットのバイト数, カード番号の位置, まとめ方)
#   まとめ方: "tok" = スロットごとに 1 トークン / ("bag", k) = k スロットずつ平均して 1 トークン
TOKEN_BLOCKS = [
    ("hand", 92, 9, 10, (0,), "tok"),
    ("opp_known_hand", 182, 9, 2, (0,), "tok"),
    ("opp_tutor", 200, 6, 12, (0, 2), "tok"),
    ("board", 272, 10, 16, (0,), "tok"),
    ("emblem", 432, 10, 8, (0,), "tok"),
    ("faith", 512, 8, 6, (0,), "tok"),
    ("choice", 560, 16, 6, (2,), "tok"),
]
HISTORY = (880, 32, 4)  # 自分 32・相手 32、新しい順。カードは 0
BAG_BLOCKS = [
    ("graveyard", 1152, 64, 3, 32),
    ("banished", 1344, 16, 3, 8),
    ("destroyed_followers", 1392, 16, 3, 8),
    ("destroyed_amulets", 1440, 16, 4, 8),
    ("follower_entries", 1504, 16, 3, 8),
    ("deck", 1552, 40, 2, 40),
]
GLOBALS = (0, 92, (68,))
MISC_RANGES = [(1136, 1152), (1632, 1792)]  # 履歴マスク、末尾の小さい欄（進み具合・攻撃禁止など）


def _feature_table() -> torch.Tensor:
    v = torch.arange(256, dtype=torch.float32)
    bits = ((torch.arange(256)[:, None] >> torch.arange(8)[None, :]) & 1).float()
    return torch.cat([(v / 255)[:, None], (v.clamp(max=10) / 10)[:, None], bits], 1)  # [256, 10]


def _cols(stride: int, cards) -> list[int]:
    skip = {c for k in cards for c in (k, k + 1)}
    return [i for i in range(stride) if i not in skip]


class TfNet(nn.Module):
    def __init__(self, d_model: int = 256, layers: int = 4, heads: int = 8, ff: int = 1024, hist_per_side: int = 16, dropout: float = 0.0):
        super().__init__()
        self.cfg = {"d_model": d_model, "layers": layers, "heads": heads, "ff": ff, "hist_per_side": hist_per_side}
        d = d_model
        self.register_buffer("ftab", _feature_table(), persistent=False)
        self.card = nn.Embedding(VOCAB, d, padding_idx=0)
        nn.init.normal_(self.card.weight, std=0.02)
        with torch.no_grad():
            self.card.weight[0].zero_()

        def proj(nbytes: int) -> nn.Linear:
            return nn.Linear(nbytes * F_PER_BYTE, d)

        self.g_proj = proj(GLOBALS[1] - len(GLOBALS[2]) * 2)
        self.misc_proj = proj(sum(b - a for a, b in MISC_RANGES))
        self.tok_proj = nn.ModuleList(proj(len(_cols(st, cards))) for _, _, _, st, cards, _ in TOKEN_BLOCKS)
        self.hist_proj = proj(HISTORY[2] - 2)
        self.bag_proj = nn.ModuleList(proj(st - 2) for _, _, _, st, _ in BAG_BLOCKS)
        self.bag_count = nn.ModuleList(nn.Linear(1, d) for _ in BAG_BLOCKS)
        n_tok = 3 + sum(n for _, _, n, _, _, _ in TOKEN_BLOCKS) + 2 * hist_per_side + sum(n // k for _, _, n, _, k in BAG_BLOCKS)
        self.n_tok = n_tok
        self.pos = nn.Parameter(torch.randn(n_tok, d) * 0.02)  # トークンの種類と位置（どの欄の何番目か）
        self.cls = nn.Parameter(torch.zeros(d))
        enc = nn.TransformerEncoderLayer(d, heads, ff, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.enc_norm = nn.LayerNorm(d)

        # 行動の問い：番号の埋め込み＋行動欄（2 B）＋指すトークン 2 つ
        ref1, ref2 = self._action_refs()
        self.register_buffer("ref1", ref1, persistent=False)
        self.register_buffer("ref2", ref2, persistent=False)
        self.act_pos = nn.Parameter(torch.randn(A, d) * 0.02)
        self.act_proj = proj(2)
        self.ref1_proj = nn.Linear(d, d)
        self.ref2_proj = nn.Linear(d, d)
        dec = nn.TransformerDecoderLayer(d, heads, ff, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec, 1)
        self.act_norm = nn.LayerNorm(d)
        self.policy = nn.Linear(d, 1)
        self.value = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    # トークンの並び（位置）: 0 CLS, 1 全体, 2 その他, 3.. 手札 9, 相手の手札 9, サーチ条件 6, 盤面 10, 紋章 10, 信仰 8, 選択肢 16, 履歴, まとめ
    def _start(self, name: str) -> int:
        i = 3
        for n, _, k, _, _, _ in TOKEN_BLOCKS:
            if n == name:
                return i
            i += k
        raise KeyError(name)

    def _action_refs(self):
        CLS, GLB = 0, 1
        hand, board, choice = self._start("hand"), self._start("board"), self._start("choice")
        r1, r2 = [CLS] * A, [CLS] * A
        for i in range(9):
            r1[1 + i] = hand + i  # 手札 i を出す
        for j in range(5):
            for k in range(6):  # 盤面 j で攻撃。k=0 は相手リーダー、1〜5 は相手の盤面
                a = 10 + j * 6 + k
                r1[a], r2[a] = board + j, (GLB if k == 0 else board + 5 + k - 1)
            r1[40 + j] = board + j  # 進化
            r1[106 + j] = board + j  # 超進化
        for c in range(16):
            r1[45 + c] = choice + c
        for a in range(61, 79):
            r1[a] = GLB  # 墓地のページ・墓地のカード
        for i in range(9):
            for m in range(3):
                r1[79 + i * 3 + m] = hand + i  # 手札 i をモード m で出す
        r1[111] = GLB  # 追加 PP
        return torch.tensor(r1), torch.tensor(r2)

    def _feats(self, x: torch.Tensor) -> torch.Tensor:
        """uint8 相当の long [..., k] → [..., k*10]"""
        return self.ftab[x].flatten(-2)

    @staticmethod
    def _card(x: torch.Tensor, k: int) -> torch.Tensor:
        return (x[..., k] + 256 * x[..., k + 1]).clamp_(max=VOCAB - 1)

    def forward(self, obs: torch.Tensor):
        x = obs.long() if obs.dtype == torch.uint8 else obs.round().long()
        B = x.shape[0]
        h = self.cfg["hist_per_side"]
        toks = [self.cls.expand(B, 1, -1)]
        g0, gn, gc = GLOBALS
        g = x[:, g0:g0 + gn]
        gcols = _cols(gn, gc)
        toks.append((self.g_proj(self._feats(g[:, gcols])) + sum(self.card(self._card(g, k)) for k in gc))[:, None])
        misc = torch.cat([x[:, a:b] for a, b in MISC_RANGES], 1)
        toks.append(self.misc_proj(self._feats(misc))[:, None])
        for (_, off, n, st, cards, _), pj in zip(TOKEN_BLOCKS, self.tok_proj):
            s = x[:, off:off + n * st].reshape(B, n, st)
            t = pj(self._feats(s[..., _cols(st, cards)]))
            for k in cards:
                t = t + self.card(self._card(s, k))
            toks.append(t)
        off, per, st = HISTORY
        s = x[:, off:off + 2 * per * st].reshape(B, 2, per, st)[:, :, :h].reshape(B, 2 * h, st)
        toks.append(self.hist_proj(self._feats(s[..., 2:])) + self.card(self._card(s, 0)))
        for (_, off, n, st, k), pj, pc in zip(BAG_BLOCKS, self.bag_proj, self.bag_count):
            s = x[:, off:off + n * st].reshape(B, n // k, k, st)
            cid = self._card(s, 0)
            present = (cid > 0).float()[..., None]
            e = (pj(self._feats(s[..., 2:])) + self.card(cid)) * present
            cnt = present.sum(2)
            toks.append(e.sum(2) / cnt.clamp(min=1) + pc(cnt / k))
        z = torch.cat(toks, 1) + self.pos
        z = self.enc_norm(self.encoder(z))
        act = x[:, 656:656 + A * 2].reshape(B, A, 2)
        q = self.act_pos + self.act_proj(self._feats(act)) + self.ref1_proj(z[:, self.ref1]) + self.ref2_proj(z[:, self.ref2])
        q = self.act_norm(self.decoder(q, z))
        logits = self.policy(q).squeeze(-1)
        value = torch.tanh(self.value(z[:, 0])).squeeze(-1)
        return logits, value


def tf_ckpt(net: TfNet, extra: dict) -> dict:
    """方策だけの .pt（train_ppo.load_net / eval_ppo.py が読める形）。"""
    return {"arch": "tf", "cfg": dict(net.cfg), "model": {k: v.detach().cpu() for k, v in net.state_dict().items()}, **extra}


def load_tf(ck: dict) -> TfNet:
    net = TfNet(**ck["cfg"])
    net.load_state_dict(ck["model"])
    return net


def export_onnx(model: nn.Module, path: Path) -> None:
    """BCNet と同じ入出力（obs float32[N,1792] 0〜255 → logits[N,112], value[N]）。"""
    model = model.cpu().float().eval()
    warnings.filterwarnings("ignore")
    dummy = torch.zeros(2, OBS)
    torch.onnx.export(model, (dummy,), str(path), input_names=["obs"], output_names=["logits", "value"],
                      dynamic_axes={"obs": {0: "n"}, "logits": {0: "n"}, "value": {0: "n"}}, opset_version=17, dynamo=False)
