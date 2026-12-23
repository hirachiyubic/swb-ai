"""モデルを14デッキのルールBotと対局させ、第11弾のデッキといままでのデッキでの勝率を測る（探索なし）。

    python -B measure.py --bundle bundle11.json --old-decks old_decks.json --out result.json 学習前=a.onnx 学習後=b.onnx

どのモデルも同じデッキ・同じ種・同じ相手で戦う。いままでのデッキは、第11弾の環境でも使えるものをクラスごとに 2 個まで。
rules という名前を渡すと、その席もデッキごとのルールBotが打つ（比べる目安。第11弾のデッキだけ）。
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "stage10"):
    if (p / "rulebot.py").exists():
        sys.path.insert(0, str(p))
        break
import plans  # noqa: E402
import rulebot  # noqa: E402

BOOK, OLD, NETS = None, None, {}


class NetBot:
    """一番点の高い合法手を打つ。融合を開いてはやめる手を繰り返さないよう、やめたターンはもう融合を始めない。"""

    def __init__(self, sess):
        self.sess, self.stopped = sess, None

    def act(self, game):
        x = np.frombuffer(game.observation_v4(), np.uint8).astype(np.float32)[None]
        logits = self.sess.run(["logits"], {"obs": x})[0][0]
        for a in sorted(game.legal_actions(), key=lambda a: -logits[a]):
            d = rulebot.sc.describe_action(game, a)
            if '"begin_fusion"' in d and self.stopped == game.turn:
                continue
            if '"fusion:cancel"' in d:
                self.stopped = game.turn
            return a


def two_each(path):
    seen, out = defaultdict(int), []
    for d in json.loads(Path(path).read_text(encoding="utf-8"))["decks"]:
        seen[d["class_id"]] += 1
        if seen[d["class_id"]] <= 2:
            out.append((d["agent"], d["card_ids"], d["class_id"]))
    return out


def start(bundle, old, models):
    global BOOK, OLD
    rulebot.sc.load_bundle(str(bundle))
    BOOK, OLD = rulebot.CardBook(str(bundle)), two_each(old)
    import onnxruntime as ort
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    for name, path in models.items():
        if name != "rules":
            NETS[name] = ort.InferenceSession(path, opt, providers=["CPUExecutionProvider"])


def match(job):
    model, group, i, foe, seed = job
    decks = plans.load()
    if group == "new":
        key = list(decks)[i]
        name, cards, cls = key, decks[key]["cards"], decks[key]["class_id"]
    else:
        name, cards, cls = OLD[i]
    bot = NetBot(NETS[model]) if model != "rules" else rulebot.RuleBot(BOOK, decks[name]["plan"])
    other = decks[foe]
    winner, _ = rulebot.play_game([bot, rulebot.RuleBot(BOOK, other["plan"])], [(cards, cls), (other["cards"], other["class_id"])], seed, seed % 2)
    return model, group, name, winner == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="名前=ONNX。rules はルールBot")
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--old-decks", type=Path, required=True)
    ap.add_argument("--games", type=int, default=6, help="デッキと相手の組ごとの局数")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", type=Path)
    x = ap.parse_args()
    models = dict(m.split("=", 1) if "=" in m else (m, "") for m in x.models)
    foes, n_old = list(plans.load()), len(two_each(x.old_decks))
    jobs = [(m, g, i, foe, 40_000 + 97 * s + 13 * i + j) for m in models for g, n in (("new", 14), ("old", n_old)) if not (m == "rules" and g == "old")
            for i in range(n) for j, foe in enumerate(foes) for s in range(x.games)]
    won = defaultdict(list)
    with ProcessPoolExecutor(x.workers, initializer=start, initargs=(x.bundle, x.old_decks, models)) as ex:
        for m, g, name, w in ex.map(match, jobs, chunksize=16):
            won[m, g].append(w)
            won[m, g, name].append(w)
    res = {}
    for m in models:
        res[m] = {}
        for g, label in (("new", "第11弾のデッキ"), ("old", "いままでのデッキ")):
            if won[m, g]:
                p, n = float(np.mean(won[m, g])), len(won[m, g])
                res[m][g] = {"win_rate": p, "stderr": math.sqrt(p * (1 - p) / n), "games": n,
                             "decks": {k[2]: float(np.mean(v)) for k, v in won.items() if len(k) == 3 and k[:2] == (m, g)}}
                print(f"{m}｜{label}｜{p:.1%} ± {res[m][g]['stderr']:.1%}（{n:,} 局）", flush=True)
    if x.out:
        x.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
