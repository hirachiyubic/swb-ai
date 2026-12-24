"""ルールBotの土台。1手ごとに「見えている情報」だけで決める。

順番: マリガン → リーサル → PPを一番よく使えるカードの組み合わせ → 進化 → 攻撃 → 起動 → ターン終了。
カードの良し悪しは bundle.json に書かれた効果を読んで点数にするので、カードごとの表は要らない。
デッキごとの違い（温存、使う順番、進化先、顔を殴る度合い）は plans.py に書く。
"""
import json

import swb_core as sc

WARD, STORM, RUSH, BANE, DRAIN = "守护", "疾驰", "突进", "必杀", "吸血"
BARRIER, AURA, INTIMIDATE, AMBUSH = "屏障", "灵气", "威慑", "潜行"
FOLLOWER, SPELL = "随从", "法术"


class CardBook:
    """bundle.json を、カード番号から引ける形にしたもの。"""

    def __init__(self, path):
        with open(path, encoding="utf-8") as fh:
            b = json.load(fh)
        self.card = {c["card_id"]: c for c in b["cards"]}
        self.words = {i: set(w) for i, w in b["intrinsic_keyword_defs"]}
        self.rule = {}
        for r in b["rules"]:
            self.rule.setdefault(r["card_id"], {}).setdefault(r["trigger"], []).extend(r["operations"])
        self.modes = {i: {m["mode_id"]: m for m in ms} for i, ms in b["play_modes"]}
        self.listen = {i: ls for i, ls in b["listener_defs"]}
        self.act_cost = {i: d.get("cost") or 0 for i, d in b["activation_defs"]}
        self.passive = {}
        for i, ps in b["passives"]:
            self.passive[i] = {p["kind"] for p in ps}
            self.words.setdefault(i, set())
            self.words[i] -= {p["keyword"] for p in ps if p["kind"] == "non_intrinsic_keyword"}

    def ops(self, cid, trigger):
        return self.rule.get(cid, {}).get(trigger, [])

    def is_follower(self, cid):
        return self.card[cid]["card_type"] == FOLLOWER


def word_value(words, atk, foes=True):
    v = 0.0
    v += 1.5 * (WARD in words) + 1.5 * (BANE in words) + 1.0 * (DRAIN in words) + 1.5 * (BARRIER in words)
    v += 1.0 * (AURA in words) + 1.0 * (INTIMIDATE in words) + 1.0 * (AMBUSH in words)
    if STORM in words:
        v += 0.8 * atk
    elif RUSH in words and foes:
        v += 1.0
    return v


def unit_value(u):
    """場のフォロワー1体の価値。"""
    if u.get("kind") != "unit":
        return 2.0
    v = u["atk"] + 0.8 * u["hp"] + word_value(set(u["kw"]), 0, False) + 1.5 * (u.get("barrier") or 0)
    return max(v, 0.5)


class View:
    def __init__(self, game, seat, book, plan):
        self.raw = json.loads(sc.live_view(game, seat, 0))
        self.me, self.opp = self.raw["me"], self.raw["opp"]
        self.book, self.plan = book, plan
        self.pp, self.turn = self.me["pp"], self.me["turns_started"]
        self.mine = [u for u in self.me["board"] if u["kind"] == "unit"]
        self.foes = [u for u in self.opp["board"] if u["kind"] == "unit"]
        for side in (self.me, self.opp):
            for u in side["board"]:
                u["kw"] = set(u.get("kw") or []) | book.words.get(u["card"], set()) - set(u.get("kw_removed") or [])
                if u["kind"] == "unit" and u.get("ambush") is False:
                    u["kw"].discard(AMBUSH)
        self.space = 5 - len(self.me["board"])
        self.hand = self.me["hand"]
        self.info = self.me["hand_info"]

    def cost(self, slot):
        info = self.info[slot] if slot < len(self.info) else {}
        return info.get("cost", self.book.card[self.hand[slot]]["cost"])

    def visible_foes(self):
        return [u for u in self.foes if not (u["kw"] & {AMBUSH})]

    def targetable(self):
        return [u for u in self.foes if not (u["kw"] & {AMBUSH, AURA})]


class Judge:
    """カードの効果（部品の列）を点数にする。"""

    def __init__(self, view, boost=0, paid=0, others=0):
        self.v, self.boost, self.paid, self.others = view, boost, paid, others
        self.space = view.space
        self.atk = 0

    # ---- 条件と数
    def number(self, e):
        v, t = self.v, e["type"]
        vals = [self.number(x) for x in e.get("values") or []]
        if t == "constant":
            return e.get("value", 0)
        if t == "add":
            return sum(vals)
        if t == "subtract":
            return max(vals[0] - sum(vals[1:]), 0)
        if t == "source_spellboost_count":
            return self.boost
        if t == "source_cost":
            return self.paid
        if t == "source_attack":
            return self.atk
        if t == "controller_board_count":
            f = (e.get("board_filter") or {}).get("tribe_name")
            return sum(1 for u in v.me["board"] if not f or v.book.card[u["card"]]["tribe_name"] == f)
        if t == "controller_hand_count":
            f = e.get("card_filter") or {}
            return sum(1 for c in v.hand if f.get("class_id") in (None, v.book.card[c]["class_id"]))
        if t == "controller_deck_count":
            f = e.get("card_filter") or {}
            return sum(1 for c in v.me["deck"] if f.get("class_id") in (None, v.book.card[c]["class_id"]))
        if t == "controller_leader_damaged_this_turn":
            return v.me.get("leader_damaged_this_turn", 0) + self.v.plan.will_hurt(v)
        if t == "controller_health":
            return v.me["hp"]
        if t == "opponent_health":
            return v.opp["hp"]
        if t == "opponent_leader_missing_health":
            return v.opp["max_hp"] - v.opp["hp"]
        if t == "controller_entered_follower_distinct_count":
            f = (e.get("card_filter") or {}).get("tribe_name")
            return len({c for c in v.me.get("entered", []) if not f or v.book.card[c]["tribe_name"] == f})
        if t == "controller_earth_sigils":
            return sum(u.get("stack", 0) for u in v.me["board"])
        return 2

    def holds(self, c):
        """1 = 満たす、0 = 満たさない、0.5 = 分からない。"""
        v, t, n = self.v, c["type"], c.get("value", 0)
        if t == "not":
            return 1 - self.holds(c["conditions"][0])
        if t in ("all", "any"):
            r = [self.holds(x) for x in c["conditions"]]
            return min(r) if t == "all" else max(r)
        if t == "compare":
            a, b = self.number(c["left"]), self.number(c["right"])
            return float({"<": a < b, "<=": a <= b, "==": a == b, "!=": a != b, ">=": a >= b, ">": a > b}[c.get("operator") or ">="])
        if t == "controller_overflow":
            return float(v.me["max_pp"] >= 7)
        if t == "controller_max_mana_at_least":
            return float(v.me["max_pp"] >= n)
        if t == "controller_combo_at_least":
            return float(v.me.get("cards_played_this_turn", 0) + 1 >= n)
        if t == "source_spellboost_count_at_least":
            return float(self.boost >= n)
        if t == "controller_shadows_at_least":
            return float(v.me.get("shadows", 0) >= n)
        if t == "controller_cooperation_at_least":
            return float((v.me.get("cooperation") or 0) >= n)
        if t in ("controller_health_at_most", "controller_health_at_least"):
            return float(v.me["hp"] <= n if t.endswith("most") else v.me["hp"] >= n)
        if t == "controller_health_greater_than_opponent":
            return float(v.me["hp"] > v.opp["hp"])
        if t == "controller_super_evolution_unlocked":
            return float(v.turn >= 6)
        if t == "controller_board_count_at_least":
            return float(len(v.me["board"]) >= n)
        return 0.5

    # ---- 部品
    def token(self, cid):
        c = self.v.book.card[cid]
        if c["card_type"] != FOLLOWER:
            return 2.0
        return c["attack"] + 0.8 * c["life"] + word_value(self.v.book.words.get(cid, set()), c["attack"], bool(self.v.foes))

    def damage(self, n, u):
        if u.get("barrier"):
            return 1.0
        return unit_value(u) + 0.5 if u["hp"] <= n else 0.35 * n

    def score(self, ops):
        return sum(self.one(o) for o in ops)

    def one(self, o):
        v, k, t = self.v, o["kind"], o.get("target", "")
        rate = 1.0
        limits = {}
        for c in o.get("conditions") or []:
            if c["type"] in ("target_health_at_most", "target_health_at_least"):
                limits[c["type"]] = c["value"]
            else:
                rate *= self.holds(c)
        if k == "conditional":
            return rate * self.score(o.get("then_operations") or []) + (1 - rate) * self.score(o.get("else_operations") or [])
        if rate == 0:
            return 0.0
        n = self.number(o["amount_expr"]) if o.get("amount_expr") else o.get("amount", 0)
        n2 = self.number(o["secondary_expr"]) if o.get("secondary_expr") else o.get("secondary_amount", 0)
        foes = v.foes
        if limits:
            foes = [u for u in foes if limits.get("target_health_at_least", 0) <= u["hp"] <= limits.get("target_health_at_most", 99)]
        pick = [u for u in foes if not (u["kw"] & {AMBUSH, AURA})] if t.startswith(("enemy", "previous")) else foes
        return rate * self._one(o, k, t, n, n2, foes, pick)

    def _one(self, o, k, t, n, n2, foes, pick):
        v, plan = self.v, self.v.plan
        if k in ("damage_unit", "destroy", "banish", "transform", "distribute_damage"):
            if t in ("self", "own_unit", "own_board"):
                return -1.0
            gain = (lambda u: self.damage(n, u)) if k in ("damage_unit", "distribute_damage") else (lambda u: unit_value(u) + 0.5)
            if "all_units" in t or t in ("all_board", "random_any_unit"):
                own = sum(gain(u) for u in v.mine)
                total = sum(gain(u) for u in foes) - own
                return total if t != "random_any_unit" else self.top_attack()
            if k == "distribute_damage":
                left, got = n, 0.0
                for u in foes:
                    if left > 0:
                        got += self.damage(left, u)
                        left -= u["hp"]
                return got
            if t.startswith("all_enemy"):
                return sum(gain(u) for u in foes) + (plan.face * n if t.endswith("leader") else 0)
            if t.startswith("random_enemy"):
                return sum(gain(u) for u in foes) / len(foes) if foes else 0.0
            best = sorted((gain(u) for u in pick), reverse=True)[:max(o.get("target_count") or 1, 1)]
            if best:
                return sum(best)
            return plan.face * n if t.endswith("leader") else 0.0
        if k == "damage_leader":
            if t == "own_leader":
                return -99.0 if v.me["hp"] <= n else -plan.pain * n * (2 if v.me["hp"] - n <= 6 else 1)
            hurt = 0 if t == "enemy_leader" else plan.pain * n
            return 99.0 if v.opp["hp"] <= n else plan.face * n - hurt
        if k == "heal_leader":
            low = v.me["max_hp"] - v.me["hp"]
            return min(n, low) * (0.9 if v.me["hp"] <= 10 else 0.5) - (0.5 * n if t == "all_leaders" else 0)
        if k in ("draw", "draw_filtered"):
            sign = -1 if t == "enemy_leader" else 1
            room = max(9 - len(v.hand), 0) if sign > 0 else n
            return sign * 1.8 * min(n, room)
        if k == "add_card":
            return -1.0 if t == "enemy_leader" else 1.4 if len(v.hand) < 9 else 0.0
        if k in ("summon", "summon_copy", "summon_exact_copy", "summon_source_card"):
            if self.space <= 0:
                return 0.0
            self.space -= 1
            return self.token(o["card_id"]) if o.get("card_id") in v.book.card else 4.0
        if k == "buff_unit":
            if n < 0 or n2 < 0:
                units = foes if "enemy" in t else pick
                got = [self.damage(-n2, u) for u in units] or [0.0]
                return sum(got) if t.startswith("all") else max(got)
            size = n + 0.8 * n2
            if t.startswith("all_own"):
                f = (o.get("board_filter") or {}).get("tribe_name")
                return size * sum(1 for u in v.mine if not f or v.book.card[u["card"]]["tribe_name"] == f)
            if t == "own_unit" and not v.mine:
                return 0.0
            return size
        if k == "add_keyword":
            if t == "own_unit" and not v.mine:
                return 0.0
            return 1.0
        if k == "evolve_unit":
            return 3.6
        if k == "super_evolve_unit":
            return 6.0
        if k in ("gain_emblem", "add_emblem"):
            return plan.crest
        if k == "change_max_mana":
            return 4.5 if v.me["max_pp"] < 10 else 0.0
        if k == "restore_mana":
            return 1.0 * n
        if k == "spellboost_hand":
            return 0.45 * n * plan.boost
        if k == "add_earth_sigils":
            return 0.8 * n
        if k == "earth_rite":
            stock = sum(u.get("stack", 0) for u in v.me["board"])
            return self.score(o["earth_rite_operations"]) if stock >= (n or 1) else 0.0
        if k == "necromancy":
            return self.score(o["necromancy_operations"]) if v.me.get("shadows", 0) >= n else 0.0
        if k == "reanimate":
            dead = [v.book.card[d["card"]] for d in v.me.get("destroyed", []) if v.book.is_follower(d["card"])]
            best = max((c["cost"] for c in dead if c["cost"] <= n), default=0)
            return self.token(max((c for c in dead if c["cost"] == best), key=lambda c: c["attack"])["card_id"]) if best and self.space > 0 else 0.0
        if k == "return_to_hand":
            return 1.0 if t.startswith("enemy") and pick else 0.5 if len(v.me["board"]) else -9.0
        if k in ("return_to_deck", "discard"):
            return -1.0 * max(len(v.hand) - 1, 0) if t.startswith("all") else -0.8 if len(v.hand) > 1 else 0.0
        if k == "repeat":
            return n * self.score(o["repeat_operations"]) if n < 8 else 8.0
        if k == "choose_one":
            return max(self.fork(x["operations"]) for x in o["choose_one_options"])
        if k == "add_attack_restriction":
            return max((0.6 * u["atk"] for u in pick), default=0.0) if t != "previous_target" else 1.0
        if k == "change_cost":
            return 1.5 * (n or 2) if len(v.hand) > 1 else 0.0
        if k == "change_deck_cost":
            return 2.0
        if k == "restore_evolution_points":
            return 2.5
        if k == "grant_ignores_ward":
            wards = any(WARD in u["kw"] for u in v.foes)
            return max((plan.face * u["atk"] for u in v.mine if u.get("leader_attack")), default=0.0) if wards else 0.0
        if k == "grant_attack_ability":
            return 1.5 * len(v.foes) + 1
        if k == "buff_hand_card":
            return 0.6 * (n + 0.8 * n2) if any(v.book.is_follower(c) for c in v.hand) else 0.0
        if k == "optional":
            return self.score(o.get("optional_operations") or [])
        if k == "target_exists":
            return 0.5 * self.score(o.get("then_operations") or [])
        if k == "select_targets":
            return 0.0
        return 0.5

    def top_attack(self):
        v = self.v
        units = v.mine + v.foes
        if not units:
            return 0.0
        top = max(u["atk"] for u in units)
        tied = [u for u in units if u["atk"] == top]
        return sum(unit_value(u) * (1 if u in v.foes else -1) for u in tied) / len(tied)

    def fork(self, ops):
        j = Judge(self.v, self.boost, self.paid)
        j.space = self.space
        return j.score(ops)


class RuleBot:
    """plan（plans.py）に従って動く。book は CardBook。"""

    def __init__(self, book, plan):
        self.book, self.plan = book, plan
        self.last = None  # 最後に使ったカード。選択肢の意味を決めるために覚えておく

    # ---------- 入口 ----------
    def act(self, game):
        seat = game.decision_player
        legal = game.legal_actions()
        if len(legal) == 1:
            return legal[0]
        opts = [dict(json.loads(sc.describe_action(game, a)), a=a) for a in legal]
        v = View(game, seat, self.book, self.plan)
        if any(o["type"] == "choose" for o in opts):
            return self.choose(v, [o for o in opts if o["type"] == "choose"], opts)
        o = self.main(v, opts)
        self.last = (o.get("card"), {"play": "play", "play_special": "play"}.get(o["type"], o["type"]), o.get("mode"))
        return o["a"]

    def main(self, v, opts):
        kinds = {}
        for o in opts:
            kinds.setdefault(o["type"], []).append(o)
        attacks = kinds.get("attack", [])
        o = self.lethal(v, attacks)
        if o:
            return o
        # 場が埋まっているときは、先に攻撃して場所を空ける
        if v.space <= 0 and any(self.book.is_follower(c) for c in v.hand):
            o = self.attack(v, attacks, trade_only=True)
            if o:
                return o
        o = self.play(v, kinds.get("play", []) + kinds.get("play_special", []), kinds.get("use_extra_pp"))
        if o:
            return o
        o = self.activate(v, kinds.get("activate", []))
        if o:
            return o
        o = self.evolve(v, kinds.get("evolve", []), kinds.get("super_evolve", []))
        if o:
            return o
        o = self.attack(v, attacks)
        if o:
            return o
        return kinds["end_turn"][0] if "end_turn" in kinds else opts[0]

    # ---------- マリガン・選択 ----------
    def choose(self, v, opts, everything):
        ids = [str(o["option"]["option_id"]) for o in opts]
        if ids[0].startswith("mulligan:"):
            back = self.plan.mulligan_returns(v)
            want = sum(1 << i for i in back)
            return next(o["a"] for o, i in zip(opts, ids) if int(i.split(":")[1]) == want)
        best = max(opts, key=lambda o: self.option_score(v, o))
        return best["a"]

    def source_ops(self):
        """いま選択を出している効果の部品をまとめて返す。"""
        if not self.last or self.last[0] is None:
            return []
        cid, how, mode = self.last
        if how == "play":
            ops = list(self.book.ops(cid, "fanfare")) + list(self.book.ops(cid, "play"))
            m = self.book.modes.get(cid, {}).get(mode)
            if m:
                ops = list(m["operations"]) + ([] if m.get("replace_base_operations") else ops)
            return ops
        if how == "activate":
            return list(self.book.ops(cid, "activate"))
        if how == "super_evolve":
            return list(self.book.ops(cid, "super_evolve")) + list(self.book.ops(cid, "evolve"))
        return list(self.book.ops(cid, how))

    def option_score(self, v, o):
        opt = o["option"]
        ops = list(flatten(self.source_ops()))
        target = opt.get("target") or {}
        zone, slot, owner = target.get("zone"), target.get("slot"), target.get("owner")
        if zone == "leader":
            n = next((x.get("amount", 0) for x in ops if x["kind"] == "damage_unit" and "leader" in x["target"]), 1)
            if owner == "opponent":
                return 99 if v.opp["hp"] <= n else self.plan.face * n
            return -5
        if zone == "board":
            side = v.me if owner in ("self", "me", "own") else v.opp
            u = side["board"][slot]
            if side is v.opp:
                hit = next((x for x in ops if x["target"].startswith("enemy") and x["kind"] == "damage_unit"), None)
                hit = hit or next((x for x in ops if x["kind"] == "damage_unit"), None)
                kill = any(x["kind"] in ("destroy", "banish", "transform") for x in ops)
                if u["kind"] != "unit":
                    return 1.0
                if hit and not kill:
                    n = Judge(v).number(hit["amount_expr"]) if hit.get("amount_expr") else hit.get("amount", 0)
                    return Judge(v).damage(n, u)
                return unit_value(u) + (u["atk"] if not kill else 0)
            kinds = {x["kind"] for x in ops if x["target"].startswith("own")}
            if u["kind"] != "unit":
                return 1.5 if "return_to_hand" in kinds else 0.0
            if kinds & {"destroy", "return_to_hand", "return_to_deck"}:
                used = u.get("attacked") or not u.get("can_attack")
                again = Judge(v).score(self.book.ops(u["card"], "fanfare"))
                return again - 0.5 * unit_value(u) + (1 if used else 0) - 3 * bool(u.get("evolved"))
            return unit_value(u) + 2 * bool(u.get("can_attack"))
        if zone == "hand":
            cid = v.hand[slot]
            kinds = {x["kind"] for x in ops}
            if kinds & {"return_to_deck", "discard"}:
                return -self.plan.keep_value(v, slot)
            if "change_cost" in kinds:
                return v.cost(slot)
            return self.book.card[cid]["cost"] + (self.book.card[cid]["attack"] or 0)
        # 効果を選ぶカード
        name = str(opt.get("option_id")).split(":")[-1]
        for x in ops:
            for c in x.get("choose_one_options") or []:
                if c["option_id"] == name:
                    return Judge(v).score(c["operations"]) + self.plan.option.get(name, 0)
        return self.plan.option.get(name, 0)

    # ---------- プレイ ----------
    def play_value(self, v, slot, mode, cost):
        """手札 slot を mode で使ったときの点数。"""
        cid = v.hand[slot]
        c = self.book.card[cid]
        boost = v.info[slot].get("spellboost", 0) if slot < len(v.info) else 0
        j = Judge(v, boost, cost)
        m = self.book.modes.get(cid, {}).get(mode)
        body = c["card_type"] == FOLLOWER and not (m and m.get("resulting_card_type"))
        score = 0.0
        if body:
            if v.space <= 0:
                return -9.0
            j.space -= 1
            j.atk = c["attack"]
            words = self.book.words.get(cid, set())
            score += c["attack"] + 0.8 * c["life"] + word_value(words, c["attack"], bool(v.foes))
            score += 0.5 * j.score(self.book.ops(cid, "last_words")) + 0.5 * j.score(self.book.ops(cid, "turn_end"))
            score += 1.0 * len(self.book.listen.get(cid, []))
        elif c["card_type"] != SPELL:
            if v.space <= 0:
                return -9.0
            j.space -= 1
            score += 2.0
        ops = self.book.ops(cid, "fanfare") if body else self.book.ops(cid, "play")
        if m:
            score += j.score(m["operations"])
            if m.get("replace_base_operations"):
                ops = []
        score += j.score(ops)
        return score + self.plan.adjust(v, slot, mode, cost)

    def choices(self, v, slot, pp):
        """手札 slot の使い方の一覧: [(点数, コスト, mode)]"""
        cid, cost = v.hand[slot], v.cost(slot)
        out = []
        if "cannot_be_played" in self.book.passive.get(cid, ()):
            return out
        if cost <= pp:
            out.append((self.play_value(v, slot, "normal", cost), cost, "normal"))
        for name, m in self.book.modes.get(cid, {}).items():
            if m["cost"] <= pp and (m["mode_type"] == "enhance" or cost > pp):
                out.append((self.play_value(v, slot, name, m["cost"]), m["cost"], name))
        return [x for x in out if x[0] > self.plan.floor]

    def best_set(self, v, pp):
        """pp 以内で点数の合計が最大になる組。使い残しは少し減点する。"""
        table = {0: (0.0, ())}
        for slot in range(len(v.hand)):
            ways = self.choices(v, slot, pp)
            new = dict(table)
            for used, (total, picks) in table.items():
                for s, cost, mode in ways:
                    u = used + cost
                    if u <= pp and (u not in new or new[u][0] < total + s):
                        new[u] = (total + s, picks + ((slot, mode, s),))
            table = new
        return max(table.values(), key=lambda x: x[0])

    def play(self, v, plays, extra):
        total, picks = self.best_set(v, v.pp)
        if extra and self.plan.use_extra(v):
            more, _ = self.best_set(v, v.pp + 1)
            if more >= total + 2.5:
                return extra[0]
        if not picks:
            return None
        legal = {(o["hand_slot"], o["mode"]): o for o in plays}
        ready = [(self.plan.order.get(v.hand[s], 5), -score, s, m) for s, m, score in picks if (s, m) in legal]
        if ready:
            return legal[min(ready)[2:]]
        # 選んだ使い方がいまのPPでは選べない（エンハンスが優先される）ときは、選べる中で一番よいもの
        rest = [(self.play_value(v, o["hand_slot"], o["mode"], o.get("mode_cost") or v.cost(o["hand_slot"])), -o["hand_slot"], o) for o in plays]
        rest = [r for r in rest if r[0] > self.plan.floor]
        return max(rest, key=lambda r: r[:2])[2] if rest else None

    # ---------- 進化 ----------
    def evolve(self, v, evolves, supers):
        best = None
        for sup, group in ((True, supers), (False, evolves)):
            for o in group:
                u = v.me["board"][o["board_slot"]]
                j = Judge(v)
                j.atk = u["atk"] + 2
                s = j.score(self.book.ops(u["card"], "evolve"))
                if sup:
                    s += j.score(self.book.ops(u["card"], "super_evolve")) + 1.5
                n = 3 if sup else 2
                atk = u["atk"] + n
                if not u.get("attacked"):
                    if u.get("leader_attack"):
                        s += self.plan.face * n
                    s += max([0.0] + [self.trade(dict(u, atk=atk, hp=u["hp"] + n, evolved=True, super_evolved=sup), t) for t in v.visible_foes()])
                s += 1.0 + self.plan.evolve.get(u["card"], 0) + (self.plan.super_evolve.get(u["card"], 0) if sup else 0)
                s -= self.plan.super_price if sup else self.plan.evolve_price
                if best is None or s > best[0]:
                    best = (s, o)
        return best[1] if best and best[0] > 0 else None

    # ---------- 攻撃 ----------
    def lethal(self, v, attacks):
        """顔を殴り切れるなら、守護を最小の攻撃で片づけて残りを顔へ。"""
        face = {o["attacker_slot"]: o for o in attacks if (o.get("target") or {}).get("zone") == "leader"}
        need = v.opp["hp"]
        if face and sum(v.me["board"][s]["atk"] for s in face) >= need:
            return max(face.values(), key=lambda o: v.me["board"][o["attacker_slot"]]["atk"])
        wards = [u for u in v.visible_foes() if WARD in u["kw"]]
        if not wards or face:
            return None
        ready = [(i, u) for i, u in enumerate(v.me["board"]) if u["kind"] == "unit" and u.get("can_attack") and u.get("leader_attack")]
        rush = [(i, u) for i, u in enumerate(v.me["board"]) if u["kind"] == "unit" and u.get("can_attack") and not u.get("leader_attack")]
        ward = min(wards, key=lambda u: u["hp"])
        if sum(u["atk"] for _, u in ready) < need:
            return None
        pool = sorted(rush, key=lambda x: x[1]["atk"]) + sorted(ready, key=lambda x: x[1]["atk"])
        spent = 0
        for i, u in pool:
            if u["atk"] >= ward["hp"] or BANE in u["kw"]:
                spent = u["atk"] if (i, u) in ready else 0
                if len(wards) == 1 and sum(x["atk"] for _, x in ready) - spent >= need:
                    slot = v.opp["board"].index(ward)
                    for o in attacks:
                        t = o.get("target") or {}
                        if o["attacker_slot"] == i and t.get("slot") == slot:
                            return o
        return None

    def trade(self, a, t):
        """a が t を攻撃する得。"""
        if a["atk"] <= 0:
            return -1.0
        a_kill = (a["atk"] >= t["hp"] or BANE in a["kw"]) and not t.get("barrier")
        safe = a.get("super_evolved") or a.get("barrier")
        a_dies = not safe and (t["atk"] >= a["hp"] or (BANE in t["kw"] and not a.get("super_evolved")))
        gain = unit_value(t) + 0.5 if a_kill else (0.35 * min(a["atk"], t["hp"]) if not t.get("barrier") else 1.0)
        loss = unit_value(a) if a_dies else 0.3 * min(t["atk"], a["hp"]) if not safe else 0.0
        return gain - self.plan.care * loss

    def attack(self, v, attacks, trade_only=False):
        best = None
        for o in attacks:
            a = v.me["board"][o["attacker_slot"]]
            t = o.get("target") or {}
            if t.get("zone") == "leader":
                if trade_only:
                    continue
                s = self.plan.face * a["atk"] + (0.6 if v.opp["hp"] <= 8 else 0) * a["atk"]
                s += 0.01 if a["atk"] else -1
            else:
                foe = v.opp["board"][t["slot"]]
                if foe["kind"] != "unit":
                    continue
                beats = a["atk"] >= foe["hp"] or BANE in a["kw"]
                s = self.trade(a, foe) + (1.5 if WARD in foe["kw"] and beats else 0)
                s += 0.4 * foe["atk"] * (v.me["hp"] <= 10)
                if foe["hp"] < a["atk"]:
                    s -= 0.1 * (a["atk"] - foe["hp"])
            s += self.plan.attack_bonus(v, a, t)
            if s > 0 and (best is None or s > best[0]):
                best = (s, o)
        return best[1] if best else None

    # ---------- 起動 ----------
    def activate(self, v, acts):
        best = None
        for o in acts:
            cid = o["card"]
            ops = [x for x in self.book.ops(cid, "activate") if not (x["kind"] == "destroy" and x["target"] == "self")]
            kills = any(x["kind"] == "destroy" and x["target"] == "self" for x in self.book.ops(cid, "activate"))
            s = Judge(v).score(ops) - 0.7 * self.book.act_cost.get(cid, 0) - (2.0 if kills else 0) + self.plan.activate.get(cid, 0)
            if s > 0 and (best is None or s > best[0]):
                best = (s, o)
        return best[1] if best else None


def flatten(ops):
    for o in ops:
        yield o
        for key in ("then_operations", "else_operations", "repeat_operations", "earth_rite_operations",
                    "necromancy_operations", "optional_operations"):
            yield from flatten(o.get(key) or [])
        for c in o.get("choose_one_options") or []:
            yield from flatten(c["operations"])


def play_game(bots, decks, seed, first=0, max_steps=2000, on_step=None):
    """decks: [(カード番号の列, クラス), ...]。勝った席（0/1）か、決着しなければ None。"""
    g = sc.new_game(*decks[0], *decks[1], seed, first)
    for _ in range(max_steps):
        if g.terminated or g.truncated:
            break
        seat = g.decision_player
        a = bots[seat].act(g)
        if on_step:
            on_step(g, seat, a)
        g.step(a)
    return g.winner if g.terminated else None, g.turn

