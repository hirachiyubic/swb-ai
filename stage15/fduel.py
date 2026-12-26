"""2 つのモデルを直接戦わせる（探索なし、Greedy）。両方の席に同じ一覧からクラス均等で配る。段階14 の duel.py と同じ測り方の CPU 版。

    python -B fduel.py A B --games 20000 [--kinds held --decks held15.json]
A・B は .pt（CardNet）か、受け渡しの .bin
"""
import argparse
import json
import os
import random
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("GOMP_SPINCOUNT", "1000")
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import swb_core as sc  # noqa: E402
from card_net import deepen  # noqa: E402
from fastnet import ORC, Policy, Space, prep  # noqa: E402
from share import read_bin  # noqa: E402
from train_ppo import Arena, Decks, masked  # noqa: E402

base = torch.load(HERE / "space.pt", weights_only=False)
sp = Space(base["args"], base["features"])


def vec_of(path):
    if str(path).endswith(".bin"):
        return read_bin(Path(path))[1][:sp.n_net]
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not ck["args"].get("blocks"):  # 前の形のモデルは、同じ手を打つまま新しい形に広げる
        ck = deepen(ck, sp.blocks)
    return sp.pack(ck["model"])


def duel(a, b, decks_file, kinds, games, seed=4242, envs=2048, threads=os.cpu_count()):
    """a の勝率。引き分けは 0.5。games 局を始めた順に数え、短い局に偏らないように最後まで打つ。"""
    rows = [d for d in json.loads(Path(decks_file).read_text())["decks"] if d["kind"] in kinds.split(",")]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump({"decks": rows}, fh)
    rng = random.Random(seed)
    decks = Decks(Path(fh.name), "", "uniform", 1.0, rng, Path(fh.name))
    os.unlink(fh.name)
    decks.weights = decks.my_weights
    envs = min(envs, games)
    ar = Arena(envs, threads, decks, 0.0, seed, rng)
    pa, pb = Policy(sp, a), Policy(sp, b)
    order, started = np.arange(envs), envs   # スロット → 何局目か
    res, late = np.full(games, np.nan), np.zeros(games, bool)   # late = a が後攻
    info = np.zeros(games, int)                                 # a のクラス
    cls, pair = np.zeros(envs, int), ar._new_pair

    def new_pair(i):
        p = pair(i)
        cls[i] = p[1] if ar.my_seat[i] == 0 else p[3]
        return p

    ar._new_pair = new_pair
    ar.redeal(np.arange(envs))
    with torch.inference_mode():
        while np.isnan(res).any():
            o, m = ar.views()
            x, tok, _ = prep(sp, torch.from_numpy(o))
            m = torch.from_numpy(m).bool()
            acting = ar.dp.astype(np.int64)
            mine = torch.from_numpy(acting == ar.my_seat)
            act = torch.zeros(envs, dtype=torch.long)
            for p, who in ((pa, mine), (pb, ~mine)):
                i = who.nonzero().squeeze(1)
                if len(i):
                    act[i] = masked(p(x[i], tok[i])[0], m[i]).argmax(1)
            ar.step(act.numpy())
            di = np.flatnonzero(ar.done)
            for i in di:
                if order[i] < games:
                    r = ar.rew[i]
                    late[order[i]], info[order[i]] = ar.second[i], cls[i]
                    res[order[i]] = 0.5 if r == 0 else float((r > 0) == (acting[i] == ar.my_seat[i]))
                order[i], started = started, started + 1
            ar.redeal(di)
    w = float(res.mean())
    by = {"先攻": res[~late].mean(), "後攻": res[late].mean()}
    for c, name in enumerate(("エルフ", "ロイヤル", "ウィッチ", "ドラゴン", "ナイトメア", "ビショップ", "ネメシス"), 1):
        if (info == c).any():
            by[name] = res[info == c].mean()
    return w, float(res.std() / games ** 0.5), by


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--games", type=int, default=20000)
    ap.add_argument("--decks", default=str(HERE / "decks15.json"))
    ap.add_argument("--kinds", default="ranked")
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--swap", action="store_true", help="同じ種で 2 つのモデルを入れ替えて半分ずつ打つ（配られるデッキの有利不利が打ち消される）")
    x = ap.parse_args()
    sc.load_bundle(str(HERE / "bundle.json"))
    a, b = vec_of(x.a), vec_of(x.b)
    if x.swap:
        w1, e1, b1 = duel(a, b, x.decks, x.kinds, x.games // 2, x.seed)
        w2, e2, b2 = duel(b, a, x.decks, x.kinds, x.games // 2, x.seed)
        w, e = (w1 + 1 - w2) / 2, (e1 ** 2 + e2 ** 2) ** 0.5 / 2
        # 各項目は「a が持ったとき」と「b が持ったとき」の勝率の差。＋なら a の方がうまい
        by = {k: (b1[k] - b2[k]) for k in b1 if k in b2}
        note = "　同じ席・同じクラスを持ったときの勝率の差： " + "・".join(f"{k} {v * 100:+.1f}" for k, v in by.items())
    else:
        w, e, by = duel(a, b, x.decks, x.kinds, x.games, x.seed)
        note = "　" + "・".join(f"{k} {v:.1%}" for k, v in by.items())
    print(f"{Path(x.a).stem} 対 {Path(x.b).stem}（{x.kinds}）: {w:.1%} ± {e:.1%}（{x.games:,} 局）\n{note}", flush=True)
