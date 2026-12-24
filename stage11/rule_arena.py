"""PPO の対局の一部を「学習中のモデル 対 ルールBot」にする（段階11。train_ppo.py の --rule-frac）。

ルールBot は Python で動くので、別プロセスに分けて並べる。各プロセスはルールBot の手番を自分で進め、
モデルの手番になった局面だけを返す。だから学習する側から見ると、いつも自分の手番の局面が続く。
MixedArena は、いままでの Arena（自己対戦）とルールBot 相手の枠を 1 つに見せる。
"""
import json
import multiprocessing as mp
import random
import sys
import traceback
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "stage10"):
    if (p / "rulebot.py").exists():
        sys.path.insert(0, str(p))
        break

FIELDS = (("obs", 1792, np.uint8), ("orc", 256, np.uint8), ("mask", 112, np.uint8), ("rew", 1, np.float32), ("done", 1, np.uint8),
          ("dp", 1, np.uint8), ("act", 1, np.int64), ("first", 1, np.uint8), ("old", 1, np.uint8))
MAX_MOVES = 600  # モデルの手がこれを超えたら引き分けで打ち切る


def open_fields(n, names=None):
    """共有メモリの配列を作る（names を渡せば開く）。"""
    blocks, arrays = [], {}
    for k, (name, width, dtype) in enumerate(FIELDS):
        size = n * width * np.dtype(dtype).itemsize
        b = shared_memory.SharedMemory(create=True, size=size) if names is None else shared_memory.SharedMemory(name=names[k])
        blocks.append(b)
        arrays[name] = np.ndarray((n, width) if width > 1 else (n,), dtype, buffer=b.buf)
    return blocks, arrays


class Table:
    """1 つの枠。モデルとルールBot の対局を続ける。"""

    def __init__(self, book, plans, my_decks, foe_decks, rng):
        self.book, self.plans, self.my_decks, self.foe_decks, self.rng = book, plans, my_decks, foe_decks, rng
        self.deal()

    def pick(self, decks):  # クラスを均等に引いてから、その中のデッキを引く
        return self.rng.choice(decks[self.rng.choice(list(decks))])

    def deal(self):
        import rulebot
        while True:
            me, foe = self.pick(self.my_decks), self.pick(self.foe_decks)
            self.seat, first = self.rng.randrange(2), self.rng.randrange(2)
            pair = [(d["card_ids"], d["class_id"]) for d in ((me, foe) if self.seat == 0 else (foe, me))]
            self.game = rulebot.sc.new_game(*pair[0], *pair[1], self.rng.randrange(2 ** 40), first)
            self.first, self.moves = first == self.seat, 0
            self.old = me.get("kind") == "old"
            self.bot = rulebot.RuleBot(self.book, self.plans[foe["plan"]]["plan"])
            if self.advance():
                return

    def advance(self):
        """モデルの手番まで進める。その前に終局したら False。"""
        g = self.game
        while not (g.terminated or g.truncated):
            if g.decision_player == self.seat:
                return True
            g.step(self.bot.act(g))
        return False

    def step(self, a):
        """モデルの手を打つ。(報酬, 終局したか)"""
        self.game.step(a)
        self.moves += 1
        if self.advance() and self.moves < MAX_MOVES:
            return 0.0, 0
        won = self.game.winner if self.game.terminated else None
        r = 0.0 if won is None else (1.0 if won == self.seat else -1.0)
        self.deal()
        return r, 1

    def write(self, f, i):
        g = self.game
        f["obs"][i] = np.frombuffer(g.observation_v4(), np.uint8)
        f["orc"][i] = np.frombuffer(g.observation_oracle_v4(), np.uint8)
        f["mask"][i] = 0
        f["mask"][i][g.legal_actions()] = 1
        f["dp"][i], f["first"][i], f["old"][i] = self.seat, self.first, self.old


def by_class(path, need_plan):
    out = {}
    for d in json.loads(Path(path).read_text(encoding="utf-8"))["decks"]:
        if d.get("plan") or not need_plan:
            out.setdefault(d["class_id"], []).append(d)
    return out


def worker(pipe, names, n, slots, bundle, my_path, foe_path, seed):
    try:
        import plans
        import rulebot
        rulebot.sc.load_bundle(bundle)
        book = rulebot.CardBook(bundle)
        blocks, f = open_fields(n, names)
        mine, foes, all_plans, rng = by_class(my_path, False), by_class(foe_path, True), plans.load(), random.Random(seed)
        tables = {}
        for i in slots:
            tables[i] = Table(book, all_plans, mine, foes, rng)
            tables[i].write(f, i)
        pipe.send("ok")
        while True:
            span = pipe.recv()
            if span is None:
                return
            for i in slots:
                if span[0] <= i < span[1]:
                    f["rew"][i], f["done"][i] = tables[i].step(int(f["act"][i]))
                    tables[i].write(f, i)
            pipe.send("ok")
    except (EOFError, KeyboardInterrupt):
        return
    except Exception:
        pipe.send(traceback.format_exc())


class RuleArena:
    def __init__(self, n, workers, bundle, my_path, foe_path, seed):
        self.n = n
        self.blocks, self.f = open_fields(n)
        ctx, self.pipes, self.procs = mp.get_context("spawn"), [], []
        for w in range(workers):
            here, there = ctx.Pipe()
            p = ctx.Process(target=worker, daemon=True, args=(there, [b.name for b in self.blocks], n, list(range(w, n, workers)),
                                                              str(bundle), str(my_path), str(foe_path), seed * 1009 + w))
            p.start()
            there.close()
            self.pipes.append(here)
            self.procs.append(p)
        self.wait()

    def wait(self):
        for p in self.pipes:
            r = p.recv()
            if r != "ok":
                raise RuntimeError("ルールBot のプロセスで失敗しました\n" + r)

    def step(self, actions, a, b):
        if b > a:
            self.f["act"][a:b] = actions
            for p in self.pipes:
                p.send((a, b))
            self.wait()

    def close(self):
        for p in self.pipes:
            try:
                p.send(None)
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(5)
        self.f = None
        for b in self.blocks:
            try:
                b.close()
            except BufferError:  # まだ配列が見ている。片づけは OS に任せる
                pass
            b.unlink()


class MixedArena:
    """前半・後半のどちらにも、自己対戦の枠とルールBot の枠を同じ割合で入れる（train_ppo.py が半分ずつ進めるため）。"""

    def __init__(self, base, rule):
        self.base, self.rule, self.n = base, rule, base.n + rule.n
        assert base.n % 2 == 0 and rule.n % 2 == 0
        s, r = base.n // 2, rule.n // 2
        # (全体での始まり, 終わり, 中身, 中身での始まり)
        self.parts = [(0, s, base, 0), (s, s + r, rule, 0), (s + r, 2 * s + r, base, s), (2 * s + r, self.n, rule, r)]
        width = {name: w for name, w, _ in FIELDS}
        self.obs = np.zeros(self.n * width["obs"], np.uint8)
        self.orc = np.zeros(self.n * width["orc"], np.uint8)
        self.mask = np.zeros(self.n * width["mask"], np.uint8)
        self.rew, self.done, self.dp = np.zeros(self.n, np.float32), np.zeros(self.n, np.uint8), np.zeros(self.n, np.uint8)
        self.past, self.second, self.is_rule = (np.zeros(self.n, bool) for _ in range(3))
        self.my_seat = np.zeros(self.n, np.int64)
        for a, b, src, _ in self.parts:
            self.is_rule[a:b] = src is rule
        self.env = base.env
        self.pull(0, self.n)

    def cut(self, lo, hi):
        for a, b, src, at in self.parts:
            x, y = max(a, lo), min(b, hi)
            if x < y:
                yield x, y, src, x - a + at, y - a + at

    def pull(self, lo, hi):
        for x, y, src, i, j in self.cut(lo, hi):
            for name in ("obs", "orc", "mask"):
                dst = getattr(self, name).reshape(self.n, -1)
                dst[x:y] = (src.f[name] if src is self.rule else getattr(src, name).reshape(src.n, -1))[i:j]
            get = src.f.__getitem__ if src is self.rule else lambda k: getattr(src, k)
            for name in ("rew", "done", "dp"):
                getattr(self, name)[x:y] = get(name)[i:j]
            if src is self.rule:
                self.my_seat[x:y], self.second[x:y] = src.f["dp"][i:j], src.f["first"][i:j] == 0
            else:
                self.my_seat[x:y], self.second[x:y], self.past[x:y] = src.my_seat[i:j], src.second[i:j], src.past[i:j]

    def step(self, actions, a=0, b=None):
        b = self.n if b is None else b
        was_second = self.second[a:b].copy()
        for x, y, src, i, j in self.cut(a, b):
            src.step(actions[x - a:y - a], i, j)
        self.pull(a, b)
        self.ended_second = (a, was_second)  # ルールBot の枠は次の局をもう配っているので、終わった局の先後を残す

    def redeal(self, idx):
        idx = np.asarray(idx)
        for a, b, src, at in self.parts:
            if src is self.base:
                k = idx[(idx >= a) & (idx < b)]
                src.redeal(k - a + at)
                for i in k:
                    done, rew = self.done[i], self.rew[i]
                    self.pull(i, i + 1)
                    self.done[i], self.rew[i] = done, rew

    def old_turn(self, a, b):
        """[a, b) で、いま手番の席がいままでのデッキを持っているか（train_ppo.py の --ref-old）。"""
        out = np.zeros(b - a, bool)
        for x, y, src, i, j in self.cut(a, b):
            out[x - a:y - a] = src.f["old"][i:j] if src is self.rule else src.old_turn(i, j)
        return out

    def views(self):
        return self.obs.reshape(self.n, -1), self.mask.reshape(self.n, -1)

    def turns(self):
        """枠ごとの、終わった局のターン数（ルールBot の枠は None）。"""
        inner, out = self.base.env.terminal_turns(), [None] * self.n
        for a, b, src, at in self.parts:
            if src is self.base:
                out[a:b] = inner[at:at + b - a]
        return out
