"""段階4（AlphaZero 型 / Expert Iteration）の共通部品。

- load_model: 方策ネット（段階2の BCNet）を .pt（BC / PPO / 段階4）か .onnx から読む
- Decks: 自分のデッキと相手デッキの抽選（レート重み × クラスごとの倍率）
- NetEval: swb-core の NetServer に PyTorch のネットをつなぐ（探索の葉の価値と方策をまとめて GPU で計算）
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "stage2", HERE.parent / "stage3"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))
from train_bc import BCNet, export_onnx  # noqa: E402,F401

OBS = 1792
A = 112
CLASS_NAMES = {1: "エルフ", 2: "ロイヤル", 3: "ウィッチ", 4: "ドラゴン", 5: "ナイトメア", 6: "ビショップ", 7: "ネメシス"}
NEMESIS_DECK = {
    10503210: 3, 10573310: 3, 10574120: 3, 10874110: 2, 10874120: 3,
    10974120: 2, 11002110: 1, 11003210: 3, 11071110: 3, 11072110: 3,
    11072310: 2, 11073110: 3, 11073310: 3, 11074110: 3, 11074120: 3,
}


def bundle_path(core: Path) -> str:
    return str((Path(core) / "data" / "bundle.json").resolve())


# ---------------------------------------------------------------- モデル

def load_model(path: Path | str, device="cpu") -> BCNet:
    """BCNet を .pt（{"model", "args": {hidden, hidden2}} の形、PPO の last.pt も可）か .onnx（段階2/3の書き出し）から読む。"""
    path = Path(path)
    if path.suffix == ".onnx":
        import onnx
        from onnx import numpy_helper
        m = onnx.load(str(path))
        sd = {t.name: torch.from_numpy(numpy_helper.to_array(t).copy()) for t in m.graph.initializer if t.name.split(".")[0] in ("body", "policy", "value")}
        net = BCNet(sd["body.0.weight"].shape[0], sd["body.2.weight"].shape[0])
        net.load_state_dict(sd)
    else:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck.get("arch") == "tf":  # 段階5の Transformer（入出力は BCNet と同じ）
            if (HERE.parent / "stage5").exists() and str(HERE.parent / "stage5") not in sys.path:
                sys.path.insert(0, str(HERE.parent / "stage5"))
            from tfnet import load_tf
            return load_tf(ck).to(device)
        if "args" in ck and "hidden" in ck["args"]:
            h, h2 = ck["args"]["hidden"], ck["args"]["hidden2"]
        else:  # PPO の last.pt
            h, h2 = ck["hidden"], ck["hidden2"]
        net = BCNet(h, h2)
        net.load_state_dict(ck["model"])
    return net.to(device)


def net_dims(net: BCNet) -> tuple[int, int]:
    return net.body[0].out_features, net.body[2].out_features


def policy_ckpt(net: BCNet, extra: dict) -> dict:
    """eval_ppo.py / eval_bc.py / train_ppo.py --init がそのまま読める形。"""
    h, h2 = net_dims(net)
    return {"model": {k: v.detach().cpu() for k, v in net.state_dict().items()}, "args": {"hidden": h, "hidden2": h2}, **extra}


def atomic_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------- デッキ

def parse_boost(text: str) -> dict[int, float]:
    """'1,4,5,6:2' → {1: 2.0, 4: 2.0, 5: 2.0, 6: 2.0}。'' なら倍率なし。複数指定は ';' 区切り（'4:3;1,5,6:2'）。"""
    out: dict[int, float] = {}
    for part in filter(None, (s.strip() for s in text.split(";"))):
        cls, mult = part.split(":")
        for c in cls.split(","):
            out[int(c)] = float(mult)
    return out


class Decks:
    """自分のデッキは固定、相手は opponent_decks.json の 21 デッキから引く。

    重み = exp((レート − 最高レート) / temp)（段階3と同じ、上位に多い型ほどよく当たる近似）× クラスの倍率（boost）。
    """

    def __init__(self, path: Path, my_deck: str, boost: dict[int, float], temp: float = 200.0, weighting: str = "rating",
                 me_from: Path | None = None):
        """me_from を渡すと、my_deck を相手の一覧ではなくその一覧から探す。"""
        data = json.loads(Path(path).read_text(encoding="utf-8"))["decks"]
        self.pool = [(list(d["card_ids"]), int(d["class_id"]), d.get("agent", ""), d.get("class_name", CLASS_NAMES.get(int(d["class_id"]), "")),
                      d.get("rating", 0)) for d in data]
        if my_deck.lower() == "nemesis":
            self.me = ([cid for cid, n in sorted(NEMESIS_DECK.items()) for _ in range(n)], 7, "nemesis", "ネメシス", 0)
        else:
            src = self.pool
            if me_from:
                src = [(list(d["card_ids"]), int(d["class_id"]), d.get("agent", ""), d.get("class_name", CLASS_NAMES.get(int(d["class_id"]), "")),
                        d.get("rating", 0)) for d in json.loads(Path(me_from).read_text(encoding="utf-8"))["decks"]]
            hit = [d for d in src if d[2] == my_deck]
            if not hit:
                raise SystemExit(f"--my-deck {my_deck} が {me_from or path} にありません。nemesis か次のどれか: {', '.join(d[2] for d in src)}")
            self.me = hit[0]
        top = max(d[4] for d in self.pool)
        w = [1.0 if weighting == "uniform" else math.exp((d[4] - top) / temp) for d in self.pool]
        w = [x * boost.get(d[1], 1.0) for x, d in zip(w, self.pool)]
        s = sum(w)
        self.weights = [x / s for x in w]

    def sample(self, rng: random.Random):
        return rng.choices(self.pool, self.weights)[0]

    def class_share(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for w, d in zip(self.weights, self.pool):
            name = CLASS_NAMES.get(d[1], str(d[1]))
            out[name] = out.get(name, 0.0) + w
        return out

    def describe(self) -> str:
        return "、".join(f"{k} {v:.0%}" for k, v in sorted(self.class_share().items(), key=lambda x: -x[1]))


# ---------------------------------------------------------------- 探索にネットをつなぐ

def prepare_net(net: BCNet, device) -> BCNet:
    """探索用に推論モードへ（GPU なら半精度）。"""
    net = net.to(device).eval()
    return net.half() if device.type == "cuda" else net


class NetEval:
    """swb-core の NetServer（1回の探索の葉をまとめる）に BCNet をつなぐ。

    NetServer は同時に1つの探索からしか使えないので、対局スレッドごとに1つ作る（ネット本体は共有）。
    1回の探索で数百の葉がまとめて来るので、そのまま GPU に渡しても十分大きいバッチになる。
    NetServer は葉の V4 観察（手番側の視点）を obs_buf に n 行書いてコールバックを呼ぶので、
    val_buf に価値（手番側から見た −1〜1）、logits_buf に 112 行動のロジットを書いて返す。
    """

    def __init__(self, sc, net: BCNet, device, capacity: int = 4096, min_rows: int = 1, max_wait_us: int = 0):
        self.net = net
        self.device = device
        self.half = next(net.parameters()).dtype == torch.float16
        self.obs = np.zeros(capacity * OBS, np.uint8)
        self.val = np.zeros(capacity, np.float32)
        self.logits = np.zeros(capacity * A, np.float32)
        self.mask = np.zeros(capacity * A, np.uint8)
        self.calls = 0
        self.rows = 0
        self.server = sc.NetServer(self._call, self.obs, self.val, self.logits, min_rows=min_rows, max_wait_us=max_wait_us,
                                   obs_size=OBS, mask_buf=self.mask)

    @torch.no_grad()
    def _call(self, n: int, *_):
        n = int(n)
        x = torch.from_numpy(self.obs[: n * OBS].reshape(n, OBS)).to(self.device)
        x = x.half() if self.half else x.float()
        lg, v = self.net(x)
        self.val[:n] = v.float().clamp(-1, 1).cpu().numpy()
        self.logits[: n * A] = lg.float().cpu().numpy().reshape(-1)
        self.calls += 1
        self.rows += n
        return None

    def attach(self, teacher, alpha: float, prior_k: int = 0, leaf_top: int = 0) -> None:
        teacher.set_net(self.server, alpha=alpha, prior_k=prior_k, leaf_top=leaf_top)


def make_teacher(sc, worlds: int, beam: int, seed: int, net: NetEval | None, alpha: float, prior_k: int = 0, leaf_top: int = 0):
    t = sc.Teacher(worlds=worlds, beam=beam, seed=seed)
    if net is not None:
        net.attach(t, alpha, prior_k, leaf_top)
    return t


def outcome_for(winner, seat: int) -> int:
    return 0 if winner is None else (1 if winner == seat else -1)
