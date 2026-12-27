"""段階16：ポケカ AI コンペ 1 位（Luca, PTCGNet）と同じ作りの方策・価値ネット。

    全体 1 つ・カード 1 枚ずつ・自分と相手のカード種類ごとの要約・**合法手 1 つずつ** をトークンにする
    → Transformer 3 層（幅 256・8 ヘッド・FF 512・pre-LN・GELU）で、全部が全部を見る
    → 手：全体トークンを問い、合法手トークンを鍵にした内積（ポインター）。候補の中だけで softmax
    → 価値：全体トークンと全トークンの平均をつないで Dense 256 → 1

1 位と違うのは、シャドバの観察（swb-core の obs_v4、1,792 バイト）に合わせた入力の中身だけ。
カードは番号だけに頼らず、カードデータの特徴（コスト・攻撃力・効果など 393 種）＋番号の埋め込み 64 次元で表す。
空の枠はトークンにしない（1 局面は平均 45 個ほど）。長さの近い局面をまとめて計算するので、詰め物のむだも少ない。

forward(obs uint8[N,1792], mask bool[N,112]) → logits[N,112]（打てない手は -1e9）, value[N]
mask を全部 False にすると、価値だけが使える（探索の局面の採点用。学習でも一部の局面をこの形で学ぶ）。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

A, OBS, ROWS = 112, 1792, 4097
NEG = -1e9
# (名前, 始まり, 枠の数, 1 枠のバイト数, カード番号の位置)
SLOTS = [("hand", 92, 9, 10, 0), ("opp_hand", 182, 9, 2, 0), ("tutor", 200, 6, 12, 0), ("board", 272, 10, 16, 0),
         ("emblem", 432, 10, 8, 0), ("faith", 512, 8, 6, 0), ("choice", 560, 16, 6, 2)]
# カード種類ごとの要約に入れる場所。(持ち主, 始まり, 件数, 1 件のバイト数, 数えるほかに読むバイト, 新しい順か)
ZONES = [(0, 92, 9, 10, (), False), (0, 1552, 40, 2, (), False), (0, 880, 32, 4, (2, 3), True), (0, 1152, 32, 3, (2,), False), (0, 1344, 8, 3, (2,), False),
         (0, 1392, 8, 3, (2,), False), (0, 1440, 8, 4, (2,), False), (0, 1504, 8, 3, (2,), False),
         (1, 182, 9, 2, (), False), (1, 1008, 32, 4, (2, 3), True), (1, 1248, 32, 3, (2,), False), (1, 1368, 8, 3, (2,), False),
         (1, 1416, 8, 3, (2,), False), (1, 1472, 8, 4, (2,), False), (1, 1528, 8, 3, (2,), False)]
GLOBAL = [*range(0, 68), *range(70, 92), *range(1136, 1152), *range(1632, 1792)]
HAND, BOARD, CHOICE = 0, 24, 52  # SLOTS を並べたときの、手札・場・選択肢の始まり
N_SLOT = sum(k for _, _, k, _, _ in SLOTS)
PHI = 11


def phi_table():
    v = torch.arange(256.0)
    return torch.cat([torch.stack([v / 255, v.clamp(max=10) / 10, v.clamp(max=20) / 20], 1), ((torch.arange(256)[:, None] >> torch.arange(8)) & 1).float()], 1)


def refs():
    """行動 → (元の枠, 先の枠)。-1 = なし。"""
    s, t = [-1] * A, [-1] * A
    for i in range(9):
        s[1 + i] = HAND + i
        for m in range(3):
            s[79 + 3 * i + m] = HAND + i
    for j in range(5):
        for k in range(6):
            s[10 + 6 * j + k] = BOARD + j
            if k:
                t[10 + 6 * j + k] = BOARD + 4 + k
        s[40 + j] = s[106 + j] = BOARD + j
    for c in range(16):
        s[45 + c] = CHOICE + c
    return torch.tensor(s), torch.tensor(t)


def merge(obs, mask):
    """同じ結果になる手を 1 つにまとめる（手札に同じ札が 2 枚あれば、前の札を出す手だけ残す）。[N,112] の bool"""
    h = obs[:, 92:182].reshape(-1, 9, 10)
    same = (h[:, :, None] == h[:, None]).all(3) & (h[:, :, :2] != 0).any(2)[:, :, None]
    dup = torch.tril(same, -1).any(2)
    out = mask.clone()
    out[:, 1:10] &= ~dup
    out[:, 79:106] &= ~dup.repeat_interleave(3, 1)
    return out


def add_rows(n, i, x):
    """同じ番号の行を足し合わせる。"""
    out = torch.zeros((n, *x.shape[1:]), device=x.device, dtype=x.dtype)
    if torch.onnx.is_in_onnx_export():
        return out.scatter_add(0, i[:, None].expand_as(x) if x.ndim > 1 else i, x)
    return out.index_add(0, i, x)


class Block(nn.Module):
    def __init__(self, d, heads, ff):
        super().__init__()
        self.n1, self.n2, self.heads = nn.LayerNorm(d), nn.LayerNorm(d), heads
        self.qkv, self.out, self.up, self.down = nn.Linear(d, 3 * d), nn.Linear(d, d), nn.Linear(d, ff), nn.Linear(ff, d)

    def forward(self, x, keep):
        B, L, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        if x.device.type == "cpu" and torch.is_grad_enabled():  # CPU の bf16 では、まとめ版の微分がとても遅いので自分で掛ける（結果は同じ）
            w = torch.softmax((q @ k.transpose(2, 3)).float().mul(q.shape[3] ** -0.5).masked_fill(~keep, -1e9), 3)
            y = w.to(v.dtype) @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
        x = x + self.out(y.transpose(1, 2).reshape(B, L, d))
        return x + self.down(F.gelu(self.up(self.n2(x))))


class TokenNet(nn.Module):
    def __init__(self, features, d=256, layers=3, heads=8, ff=512, card_dim=64):
        super().__init__()
        self.cfg = {"d": d, "layers": layers, "heads": heads, "ff": ff, "card_dim": card_dim}
        self.register_buffer("features", features)
        self.register_buffer("phi", phi_table(), persistent=False)
        s, t = refs()
        self.register_buffer("src", s, persistent=False)
        self.register_buffer("dst", t, persistent=False)
        self.register_buffer("gcols", torch.tensor(GLOBAL), persistent=False)
        self.card = nn.Embedding(ROWS, card_dim)
        nn.init.normal_(self.card.weight, std=0.3)
        self.card_in = nn.Linear(card_dim, d, bias=False)
        self.feat_in = nn.Linear(features.shape[1], d, bias=False)
        self.g1, self.g2 = nn.Linear(len(GLOBAL) * PHI, d), nn.Linear(d, d)
        self.state = nn.ModuleList(nn.Linear((st - 2) * PHI, d) for _, _, _, st, _ in SLOTS)
        self.place = nn.Parameter(torch.randn(N_SLOT, d) * 0.1)  # 枠の種類と番号
        self.side = nn.Parameter(torch.randn(2, d) * 0.1)
        self.zone = nn.ModuleList(nn.Linear(1 + len(by) * PHI + 3 * new, d, bias=False) for _, _, _, _, by, new in ZONES)
        self.act = nn.Parameter(torch.randn(A, d) * 0.1)
        self.act_in, self.src_in, self.dst_in, self.hit_in = nn.Linear(2 * PHI, d), nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False), nn.Linear(6, d)
        self.mix = nn.ModuleList(nn.Linear(d, d) for _ in range(3))  # カード・要約・合法手の 2 層目
        self.blocks = nn.ModuleList(Block(d, heads, ff) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.q, self.k = nn.Linear(d, d), nn.Linear(d, d)
        self.v1, self.v2 = nn.Linear(2 * d, 256), nn.Linear(256, 1)
        for b in self.blocks:  # 深いほど小さく始める
            for m in (b.out, b.down):
                nn.init.normal_(m.weight, std=0.02 / math.sqrt(2 * layers)); nn.init.zeros_(m.bias)
        nn.init.normal_(self.q.weight, std=0.01); nn.init.zeros_(self.q.bias)
        nn.init.normal_(self.v2.weight, std=0.01); nn.init.zeros_(self.v2.bias)

    # ------------------------------------------------ トークンを作る
    def expand(self, x):
        return self.phi[x.long()].flatten(1)

    def tokens(self, obs, mask):
        """(トークン [M, d], どの局面のものか [M], 局面の中の番号 [M], 合法手の (トークンの番号, 局面, 行動))。局面ごとに 全体 → カード → 要約 → 合法手。"""
        N, dev = obs.shape[0], obs.device
        table = self.feat_in(self.features) + self.card_in(self.card.weight)
        g = self.g2(F.gelu(self.g1(self.expand(obs[:, self.gcols]))))
        who, raw, at, where = [], [], 0, torch.full((N, N_SLOT + 1), -1, device=dev)
        slot = 0
        for (_, o, n, st, c), f in zip(SLOTS, self.state):
            s = obs[:, o:o + n * st].reshape(N, n, st)
            b, j = (s != 0).any(2).nonzero(as_tuple=True)
            r = s[b, j]
            cid = (r[:, c].long() + 256 * r[:, c + 1].long()).clamp(max=ROWS - 1)
            rest = torch.cat([r[:, :c], r[:, c + 2:]], 1)
            e = table.index_select(0, cid) + self.place.index_select(0, slot + j)
            if st > 2:
                e = e + f(self.expand(rest))
            where[b, slot + j] = torch.arange(at, at + b.shape[0], device=dev)
            who.append(b); raw.append(e)
            at += b.shape[0]; slot += n
        raw, who_card = torch.cat(raw), torch.cat(who)
        # カード種類ごとの要約：同じ持ち主・同じ番号の札を足し合わせる
        keys, vals = [], []
        for (own, o, n, st, by, new), f in zip(ZONES, self.zone):
            s = obs[:, o:o + n * st].reshape(N, n, st)
            cid = (s[..., 0].long() + 256 * s[..., 1].long()).clamp(max=ROWS - 1)
            b, j = (cid > 0).nonzero(as_tuple=True)
            x = [torch.ones(b.shape[0], 1, device=dev)]
            if by:
                x.append(self.expand(s[b, j][:, list(by)]))
            if new:
                x.append(torch.stack([j < 2, j < 5, j < 10], 1).float())
            keys.append((b * 2 + own) * ROWS + cid[b, j]); vals.append(f(torch.cat(x, 1)))
        key, inv = torch.unique(torch.cat(keys), return_inverse=True)
        vals = torch.cat(vals)
        s = add_rows(key.shape[0], inv, vals)
        bs = key // ROWS
        kinds, who_kind = table.index_select(0, key % ROWS) + self.side.index_select(0, bs % 2) + s, bs // 2
        # 合法手：行動の番号・コスト・指すカード（元と先）・攻撃の結果
        b, a = mask.nonzero(as_tuple=True)
        raw0 = torch.cat([raw, torch.zeros(1, raw.shape[1], device=dev, dtype=raw.dtype)])  # 最後の行 = 指すものなし
        i, j = where[b, self.src[a]], where[b, self.dst[a]]
        two = torch.stack([obs[b, 656 + 2 * a], obs[b, 657 + 2 * a]], 1)
        acts = self.act.index_select(0, a) + self.act_in(self.expand(two)) + self.src_in(raw0.index_select(0, i % raw0.shape[0])) + self.dst_in(raw0.index_select(0, j % raw0.shape[0])) + self.hit_in(self.hits(obs, b, a))
        tok = torch.cat([g, self.mix[0](F.gelu(raw)), self.mix[1](F.gelu(kinds)), self.mix[2](F.gelu(acts))])
        who = torch.cat([torch.arange(N, device=dev), who_card, who_kind, b])
        return tok, who, (tok.shape[0] - a.shape[0], b, a)

    @staticmethod
    def hits(obs, b, a):
        """攻撃したらどうなるかを先に計算して渡す：倒せるか・生き残るか・差・相手リーダーを倒せるか・残り体力。"""
        k = a - 10
        on = (k >= 0) & (k < 30)
        j, t = (k.clamp(0, 29) // 6), (k.clamp(0, 29) % 6)
        me, op = 272 + 16 * j, 272 + 16 * (4 + t)
        at = lambda o: obs[b, o].float()  # noqa: E731
        atk, life, face = at(me + 2), at(me + 3), on & (t == 0)
        unit = on & (t > 0)
        op = torch.where(unit, op, me)
        a2, l2, lead = at(op + 2), at(op + 3), obs[b, 9].float()
        return torch.stack([unit * (atk >= l2).float(), unit * (life > a2).float(), unit * ((atk - l2) / 5).clamp(-2, 2), face * (atk >= lead).float(),
                            face * (lead - atk).clamp(min=0) / 20, on.float()], 1)

    # ------------------------------------------------ 計算
    def forward(self, obs, mask, chunk=0):
        """chunk = 一度に Transformer に通す局面の数（0 = 全部）。長さの順に分けるので、分けるほど詰め物が減る。"""
        N = obs.shape[0]
        tok, who, (first, ab, aa) = self.tokens(obs, mask)
        M, dev = tok.shape[0], obs.device
        order = torch.sort(who * M + torch.arange(M, device=dev))[1]  # 局面ごとに並べる（中は 全体 → カード → 要約 → 合法手）
        n = add_rows(N, who, torch.ones_like(who))
        start = n.cumsum(0) - n
        rank = torch.zeros_like(order).scatter(0, order, torch.arange(M, device=dev))
        pos = rank - start[who]  # 局面の中の番号
        if not chunk or N <= chunk:
            h_g, h_m, h_a = self.trunk(tok, who, pos, N, n, ab, pos[first:])
        else:
            row = torch.argsort(n)
            back = torch.zeros_like(row).scatter(0, row, torch.arange(N, device=dev))  # 局面 → 並べ替えた番号
            w2, a2 = back[who], back[ab]
            hg, hm, ha, ai = [], [], [], []
            to = torch.argsort(w2, stable=True)  # トークンを、並べ替えた局面の順に
            ao = torch.argsort(a2, stable=True)
            nt, na = n[row].cumsum(0).tolist(), torch.zeros(N, dtype=torch.long, device=dev).index_add(0, a2, torch.ones_like(a2)).cumsum(0).tolist()
            t0 = a0 = 0
            for lo in range(0, N, chunk):
                hi = min(N, lo + chunk)
                ti, aj = to[t0:nt[hi - 1]], ao[a0:na[hi - 1]]
                t0, a0 = nt[hi - 1], na[hi - 1]
                x = self.trunk(tok.index_select(0, ti), w2[ti] - lo, pos[ti], hi - lo, n[row[lo:hi]], a2[aj] - lo, pos[first + aj])
                hg.append(x[0]); hm.append(x[1]); ha.append(x[2]); ai.append(aj)
            h_g, h_m = torch.cat(hg)[back], torch.cat(hm)[back]
            ha, ai = torch.cat(ha), torch.cat(ai)
            h_a = ha[torch.argsort(ai)]
        h_g, h_m, h_a = h_g.float(), h_m.float(), h_a.float()
        with torch.autocast(obs.device.type, enabled=False):
            s = (self.q(h_g).index_select(0, ab) * self.k(h_a)).sum(1) / math.sqrt(h_g.shape[1])
            logits = torch.full((N, A), NEG, device=dev).index_put((ab, aa), s)
            value = torch.tanh(self.v2(F.gelu(self.v1(torch.cat([h_g, h_m], 1))))).squeeze(1)
        return logits, value

    def trunk(self, tok, who, pos, N, n, ab, apos):
        """→ 全体トークン・平均・合法手トークン"""
        L = n.max()
        x = torch.zeros(N, L, tok.shape[1], device=tok.device, dtype=tok.dtype).index_put((who, pos), tok)
        keep = torch.arange(L, device=tok.device)[None] < n[:, None]
        for b in self.blocks:
            x = b(x, keep[:, None, None])
        x = self.norm(x)
        return x[:, 0], (x * keep[..., None]).sum(1) / n[:, None], x.flatten(0, 1).index_select(0, ab * L + apos)


def ckpt(net, **extra):
    return {"arch": "token", "cfg": net.cfg, "model": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, **extra}


def load(ck):
    net = TokenNet(torch.zeros_like(ck["model"]["features"]), **ck["cfg"])
    net.load_state_dict(ck["model"])
    return net
