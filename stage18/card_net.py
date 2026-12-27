"""カードを1枚ずつ見分ける部品を足した方策・価値ネット（段階12）。

いままでの BCNet は、2 バイトで書かれたカード番号を「0〜255 の数 2 つ」としてそのまま読んでいた。
番号が隣のカードは似た入力になり、番号がどのカードかは読み取りにくい。CardNet は BCNet に次の道を足す。

    欄ごとのカード番号 → カードの表（番号ごとの重み＋コスト・攻撃力・効果などの特徴 × 重み）→ 1 層目の出力に足す

足す道の最後の重みは 0 から始めるので、作った直後は元の BCNet とまったく同じ手を打つ。いまの強さを残したまま学び始められる。
特徴はカードデータ（bundle.json）から作る。学んでいない新カードも、似た効果のカードと近い入力になる。
入出力は BCNet と同じ（obs float32[N,1792] 0〜255 → logits[N,112], value[N]）。
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "stage2"):
    if (p / "train_bc.py").exists():
        sys.path.insert(0, str(p))
        break
import feats  # noqa: E402
from train_bc import BCNet  # noqa: E402

NARROW = 256  # 足した層の、間の幅
ROWS = 4097  # 0 = 空、1 = 不明、2〜 = カード（bundle.json の並び + 2）
# 1 枠ずつ区別する欄（始まり, 枠の数, 1 枠のバイト数, カード番号の位置）
SLOTS = [(92, 9, 10, 0), (182, 9, 2, 0), (272, 10, 16, 0), (432, 10, 8, 0), (512, 8, 6, 0), (560, 16, 6, 2)]
# まとめて足し合わせる欄（順番は使わない）。自分のデッキ、墓地（自分・相手）、直近の履歴（自分・相手）
BAGS = [(1552, 40, 2, 0), (1152, 32, 3, 0), (1248, 32, 3, 0), (880, 8, 4, 0), (1008, 8, 4, 0)]


def card_features(bundle):
    """カードごとの特徴 [ROWS, F]。コスト・攻撃力・体力・種類・クラス・能力・タイプと、いつ何をするか。"""
    b = json.loads(Path(bundle).read_text(encoding="utf-8"))
    rows, names = {}, {}

    def put(cid, name, value=1.0):
        k = names.setdefault(name, len(names))
        rows.setdefault(cid, {})
        rows[cid][k] = rows[cid].get(k, 0.0) + value

    def walk(cid, when, ops):
        for o in ops or []:
            if isinstance(o, list):  # 「どれか1つ」の候補は、候補ごとの並びになっている
                walk(cid, when, o)
                continue
            put(cid, f"{when}:{o['kind']}:{o.get('target', '')}")
            put(cid, f"op:{o['kind']}")
            if o.get("amount"):
                put(cid, f"amount:{o['kind']}", o["amount"] / 5)
            if o.get("keyword"):
                put(cid, f"gives:{o['keyword']}")
            for key, sub in o.items():
                if key.endswith("_operations") and isinstance(sub, list):
                    walk(cid, when, sub)
            for c in o.get("choose_one_options") or []:
                walk(cid, when, c.get("operations"))

    for c in b["cards"]:
        cid = c["card_id"]
        put(cid, "cost", c["cost"] / 5)
        put(cid, "attack", (c["attack"] or 0) / 5)
        put(cid, "life", (c["life"] or 0) / 5)
        for name in (f"type:{c['card_type']}", f"class:{c['class_id']}", f"tribe:{c['tribe_name']}"):
            put(cid, name)
        for w in c["keywords"]:
            put(cid, f"word:{w}")
    for r in b["rules"]:
        walk(r["card_id"], r["trigger"], r["operations"])
    for cid, modes in b["play_modes"]:
        for m in modes:
            put(cid, f"mode:{m['mode_type']}", m["cost"] / 5)
            walk(cid, m["mode_type"], m["operations"])
    for cid, defs in b["listener_defs"]:
        for d in defs:
            walk(cid, f"on:{d['event']}", d["operations"])
    source = {}
    for name, d in b["emblem_defs"]:
        source[name] = d["source_card_id"]
        for t in d["triggers"]:
            walk(d["source_card_id"], f"crest:{t['trigger']}", t["operations"])
        walk(d["source_card_id"], "crest:last_words", d["last_words"])
    out = torch.zeros(ROWS, len(names))
    for i, c in enumerate(b["cards"]):
        for k, v in rows[c["card_id"]].items():
            out[i + 2, k] = v
    common = (out != 0).sum(0) >= 3  # 1〜2 枚しか持たない特徴は、番号の重みに任せる
    return out[:, common].clamp(-4, 4)


class CardNet(BCNet):
    def __init__(self, hidden, hidden2, features, dim=32, extra=0, blocks=0):
        super().__init__(hidden, hidden2)
        self.dim, self.blocks = dim, blocks
        if extra:  # 追加の入力（feats.py）。body.0 の列を後ろに足す
            assert extra == feats.N, "追加の入力の数が、このプログラムと違います"
            self.body[0] = nn.Linear(1792 + extra, hidden)
        for i in range(blocks):  # 足した層。b の重みを 0 から始めるので、作った直後は元と同じ手を打つ
            self.add_module(f"res{i}", nn.ModuleDict({"a": nn.Linear(hidden2, NARROW), "b": nn.Linear(NARROW, hidden2)}))
        self.register_buffer("features", features)
        self.card = nn.Embedding(ROWS, dim, padding_idx=0)
        self.feature = nn.Linear(features.shape[1], dim, bias=False)
        n = sum(k for _, k, _, _ in SLOTS) + len(BAGS)
        self.mix = nn.Linear(n * dim, hidden)
        nn.init.normal_(self.card.weight, std=0.1)
        nn.init.normal_(self.feature.weight, std=0.3 / max(1.0, float((features ** 2).sum(1).mean()) ** 0.5) * 2)
        nn.init.zeros_(self.mix.weight)
        nn.init.zeros_(self.mix.bias)
        with torch.no_grad():
            self.card.weight[0] = 0
        low = [o + i * s + c for o, k, s, c in SLOTS + BAGS for i in range(k)]
        self.register_buffer("low", torch.tensor(low), persistent=False)
        self.n_slot = sum(k for _, k, _, _ in SLOTS)

    def table(self):
        return self.card.weight + self.feature(self.features)

    def forward(self, obs):
        token = (obs[:, self.low] + 256 * obs[:, self.low + 1]).long().clamp(0, ROWS - 1)
        e = nn.functional.embedding(token, self.table())
        parts, at = [e[:, :self.n_slot].flatten(1)], self.n_slot
        for _, k, _, _ in BAGS:
            parts.append(e[:, at:at + k].sum(1) / 4)
            at += k
        x = obs / 255.0
        if self.body[0].in_features > 1792:
            x = torch.cat([x, feats.extra(obs)], 1)
        h = torch.relu(self.body[0](x) + self.mix(torch.cat(parts, 1)))
        h = self.body[3](self.body[2](h))
        for i in range(self.blocks):
            m = getattr(self, f"res{i}")
            h = h + m["b"](torch.relu(m["a"](h)))
        return self.policy(h), torch.tanh(self.value(h)).squeeze(-1)


def card_args(net):
    """チェックポイントに書く設定。"""
    return {"hidden": net.body[0].out_features, "hidden2": net.body[2].out_features, "dim": net.dim, "features": net.features.shape[1],
            "extra": net.body[0].in_features - 1792, "blocks": net.blocks}


def load_card(ck):
    a = ck["args"]
    net = CardNet(a["hidden"], a["hidden2"], torch.zeros(ROWS, a["features"]), a["dim"], a.get("extra", 0), a.get("blocks", 0))
    net.load_state_dict(ck["model"])
    return net


def bake(net):
    """書き出し用に、カードの表を計算し終えた形にする（出力は同じで、ONNX が小さく速くなる）。学習には使わない。"""
    table = net.table().detach().cpu()
    net.table = lambda: table
    return net


def deepen(ck, blocks=2):
    """いままでの CardNet の .pt に、追加の入力と層を足す。はじめは元と同じ手を打つ。"""
    a = {**ck["args"], "extra": feats.N, "blocks": blocks}
    torch.manual_seed(15)
    net = CardNet(a["hidden"], a["hidden2"], torch.zeros(ROWS, a["features"]), a["dim"], feats.N, blocks)
    sd = net.state_dict()
    for k, v in ck["model"].items():
        if k == "body.0.weight":
            v = torch.cat([v, torch.zeros(len(v), feats.N)], 1)
        sd[k] = v
    for i in range(blocks):
        sd[f"res{i}.b.weight"] = torch.zeros_like(sd[f"res{i}.b.weight"])
        sd[f"res{i}.b.bias"] = torch.zeros_like(sd[f"res{i}.b.bias"])
    return {"arch": "card", "model": sd, "args": a}


def grow(ck, bundle, dim=32):
    """BCNet のチェックポイントに部品を足す。はじめは元と同じ手を打つ。"""
    torch.manual_seed(12)
    net = CardNet(ck["args"]["hidden"], ck["args"]["hidden2"], card_features(bundle), dim)
    missing, extra = net.load_state_dict(ck["model"], strict=False)
    assert not extra and all(k.split(".")[0] in ("features", "card", "feature", "mix") for k in missing), (missing, extra)
    return net


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="BCNet の .pt を CardNet の .pt にする")
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--dim", type=int, default=32)
    x = ap.parse_args()
    old = torch.load(x.src, map_location="cpu", weights_only=False)
    new = grow(old, x.bundle, x.dim)
    plain = BCNet(old["args"]["hidden"], old["args"]["hidden2"])
    plain.load_state_dict(old["model"])
    probe = torch.randint(0, 256, (64, 1792)).float()
    with torch.no_grad():
        gap = max(float((a - b).abs().max()) for a, b in zip(new(probe), plain(probe)))
    assert gap < 1e-4, gap
    torch.save({"arch": "card", "model": new.state_dict(), "args": card_args(new), "update": 0, "source": str(x.src)}, x.dst)
    print(f"カードの特徴 {new.features.shape[1]} 種・重み {sum(p.numel() for p in new.parameters()) / 1e6:.1f}M。元のモデルとの出力の差 {gap:.1e}。保存: {x.dst}")