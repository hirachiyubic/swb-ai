"""学習済みモデル（ONNX）が、使い慣れたデッキと第11弾のデッキをどれだけ動かせるかを測る。

使い方: python model_check.py --bundle bundle11.json --model ppo_fc_allclass_v1.onnx [--games 3]
相手は14デッキのルールBot。モデルは探索なしで、一番点の高い合法手を打つ。

  old_net  モデル＋第10弾までの上位デッキ（クラスごとに2個）
  new_net  モデル＋第11弾の14デッキ
  old_rule 標準のルールBot＋第10弾までの上位デッキ
  new_rule デッキごとのルールBot＋第11弾の14デッキ
"""
import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import plans
import round_robin
import rulebot

KINDS = ("old_net", "new_net", "old_rule", "new_rule")
NET = OLD = None


class NetBot:
    """融合の選択を開いてはやめる手を繰り返すことがあるので、やめたターンはもう融合を始めない。"""

    def __init__(self):
        self.stopped = None

    def act(self, game):
        x = np.frombuffer(game.observation_v4(), np.uint8).astype(np.float32)[None]
        logits = NET.run(["logits"], {"obs": x})[0][0]
        for a in sorted(game.legal_actions(), key=lambda a: -logits[a]):
            d = rulebot.sc.describe_action(game, a)
            if '"begin_fusion"' in d and self.stopped == game.turn:
                continue
            if '"fusion:cancel"' in d:
                self.stopped = game.turn
            return a


def start(bundle, model, old_decks):
    global NET, OLD
    import onnxruntime as ort
    round_robin.start(bundle)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    NET = ort.InferenceSession(model, opt)
    decks = json.loads(Path(old_decks).read_text(encoding="utf-8"))["decks"]
    OLD = {c: [list(d["card_ids"]) for d in sorted((d for d in decks if d["class_id"] == c), key=lambda d: -d["rating"])[:2]]
           for c in range(1, 8)}


def match(job):
    kind, cls, i, foe, seed = job
    decks = plans.load()
    mine = [d for d in decks.values() if d["class_id"] == cls][i]
    cards = OLD[cls][i] if kind.startswith("old") else mine["cards"]
    bot = NetBot() if kind.endswith("net") else rulebot.RuleBot(round_robin.BOOK, mine["plan"] if kind == "new_rule" else plans.Plan())
    other = decks[foe]
    winner, _ = rulebot.play_game([bot, rulebot.RuleBot(round_robin.BOOK, other["plan"])],
                                  [(cards, cls), (other["cards"], other["class_id"])], seed, seed % 2)
    return kind, cls, winner == 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--old-decks", default=str(Path(__file__).resolve().parent.parent / "data" / "train_decks_all.json"))
    p.add_argument("--games", type=int, default=3, help="デッキと相手の組ごとの試合数")
    x = p.parse_args()
    jobs = [(k, c, i, foe, 9000 + 31 * s + j) for k in KINDS for c in range(1, 8) for i in (0, 1)
            for j, foe in enumerate(plans.load()) for s in range(x.games)]
    won = defaultdict(list)
    with ProcessPoolExecutor(initializer=start, initargs=(x.bundle, x.model, x.old_decks)) as pool:
        for kind, cls, w in pool.map(match, jobs, chunksize=16):
            won[kind].append(w)
            won[kind, cls].append(w)
    print("種類       全体   エルフ ロイヤル ウィッチ ドラゴン ナイトメア ビショップ ネメシス")
    for k in KINDS:
        print(f"{k:9} {np.mean(won[k]):6.1%} ", " ".join(f"{np.mean(won[k, c]):6.0%}" for c in range(1, 8)), f" ({len(won[k])}試合)")


if __name__ == "__main__":
    main()
