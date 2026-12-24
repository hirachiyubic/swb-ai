"""第11弾のカードを swb-core のデータ（bundle.json）に足す。

使い方: python set11_cards.py <元の bundle.json> <出力先>

swb-core f6b67e8 は第10弾までしか入っていない。カードは「何が起きたら何をする」
という部品の組み合わせで書かれているので、第11弾もその部品で書いて末尾に足す。
足りない部品は set11_engine.patch が Rust 側に足す。
カードの並びは末尾に足すだけなので、既存カードの番号は変わらない。
"""
import hashlib
import json
import sys

CLASS = {0: "中立", 1: "精灵", 2: "皇家护卫", 3: "巫师", 4: "龙族", 5: "梦魇", 6: "主教", 7: "超越者"}
SNOW = "雪人"
TRIBE = {"": 0, "妖精": 5, "亡者": 6, "雷维翁": 4, "人偶": 15, "创造物": 14, "海洋": 17, SNOW: 22}
WARD, STORM, RUSH, BANE, DRAIN = "守护", "疾驰", "突进", "必杀", "吸血"
BARRIER, AURA, INTIMIDATE = "屏障", "灵气", "威慑"
KEYWORDS = {WARD, STORM, RUSH, BANE, DRAIN, BARRIER, AURA, INTIMIDATE}

# トークンの番号
SNOWMAN, SNOW_KNIGHT, WILD_SNOWMAN = 90001120, 90001130, 90001140
SNOW_ONION, SLEEPING_DRAGON = 90032111, 90041121  # 公式の番号はなく、ここで決めた番号
EIRA_PRAYER, FILLANE_CRYSTAL = 90064220, 11144122
FAIRY, BOOTS, NECKLACE, DAGGER, COIN = 90011110, 90021330, 90021340, 90021310, 90021350
DRAGON, ORCA, BAT, MIMI, COCO = 90041120, 90041130, 90051120, 90054110, 90054120
PUPPET, PUPPET_EX, LLOYD, VICTORIA = 90071110, 90071120, 90074120, 90074130
CASTLE, ANCIENT, MYSTIC, RADIANT = 90072120, 90071140, 90071150, 90071160
NINJA = 10221120


# ---- 部品 ---------------------------------------------------------------
def op(kind, target="own_leader", amount=0, second=0, **kw):
    out = {"kind": kind, "target": target}
    if amount:
        out["amount"] = amount
    if second:
        out["secondary_amount"] = second
    out.update({k: v for k, v in kw.items() if v is not None})
    return out


def draw(n=1): return op("draw", amount=n)
def heal(n, target="own_leader"): return op("heal_leader", target, n)
def face(n, target="enemy_leader"): return op("damage_leader", target, n)
def self_hit(n=1): return face(n, "own_leader")
def hit(n, target="enemy_unit", **kw): return op("damage_unit", target, n, **kw)
def buff(a, h, target="self", **kw): return op("buff_unit", target, a, h, **kw)
def kw(word, target="self", **k): return op("add_keyword", target, keyword=word, **k)
def crest(name): return op("gain_emblem", emblem_id=name)
def mana(n): return op("restore_mana", amount=n)
def boost(n=1, **k): return op("spellboost_hand", "all_own_hand", n, **k)
def repeat(expr, *ops): return op("repeat", amount_expr=expr, repeat_operations=list(ops))


_keys = iter(range(10**6))


def made(kind, card, *then):
    """カードを出す（加える）。then はその 1 枚だけに続けて行うこと。"""
    if not then:
        return [op(kind, card_id=card)]
    key = f"set11_{next(_keys)}"
    return [op(kind, card_id=card, target_key=key)] + [{**t, "target": "previous_target", "target_key": key} for t in then]


def summon(*cards): return [op("summon", card_id=c) for c in cards]
def add(*cards, target="own_leader"): return [op("add_card", target, card_id=c) for c in cards]


def when(cond, *then, other=()):
    conds = cond if isinstance(cond, list) else [cond]
    out = op("conditional", conditions=conds, then_operations=list(then))
    if other:
        out["else_operations"] = list(other)
    return out


def cond(kind, value=0, **k): return {"type": kind, **({"value": value} if value else {}), **k}
def no(c): return {"type": "not", "conditions": [c]}
def expr(kind, **k): return {"type": kind, **k}
def const(n): return expr("constant", value=n)
def compare(a, sign, b): return {"type": "compare", "left": a, "operator": sign, "right": b}


OVERFLOW = cond("controller_overflow")
HURT = compare(expr("controller_leader_damaged_this_turn"), ">=", const(1))
SNOW_F = {"tribe_name": SNOW}
EVOLVE = op("evolve_unit", "self")


def enhance(cost, *ops, instead=False):
    return {"mode_id": f"enhance_{cost}", "mode_type": "enhance", "cost": cost, "operations": list(ops),
            "replace_base_operations": instead}


def on(event, *ops, tribe=None, **k):
    f = {"card_type": "随从"} if tribe or k.pop("follower", False) else None
    if tribe:
        f["tribe_name"] = tribe
    out = {"zone": "board", "event": event, "operations": list(ops), "event_scope": "owner_event", **k}
    if f:
        out["event_filter"] = f
    return out


def trig(trigger, *ops, tribe=None, cls=None, **k):
    out = {"trigger": trigger, "operations": list(ops), **k}
    if tribe or cls is not None:
        out["event_filter"] = {"card_type": "随从", **({"tribe_name": tribe} if tribe else {}),
                               **({"class_id": cls} if cls is not None else {})}
    return out


class Cards:
    def __init__(self):
        self.cards, self.rules = [], []
        self.extra = {k: [] for k in ("countdowns", "passives", "play_modes", "emblem_defs", "activation_defs",
                                      "listener_defs", "intrinsic_keyword_defs")}

    def _card(self, cid, name, kind, cost, atk, hp, words, tribe, gain, boost_):
        token = cid >= 90000000 or cid == FILLANE_CRYSTAL
        cls = cid // 10000 % 10
        self.cards.append({
            "card_id": cid, "card_set_id": 90000 if token else 10011, "class_id": cls, "class_name": CLASS[cls],
            "name": name, "cost": cost, "card_type": kind, "attack": atk, "life": hp,
            "keywords": sorted(set(words) | set(gain)), "support_level": "set11", "is_collectible": not token,
            "fanfare_effects": [], "ability_keywords": sorted(set(words) | ({"魔力增幅"} if boost_ else set())),
            "abilities": sorted(set(words) | ({"魔力增幅"} if boost_ else set())),
            "tribe_id": TRIBE[tribe], "tribe_name": tribe})

    def _rest(self, cid, words, triggers, modes, listen, passive, act):
        for t, ops in triggers.items():
            self.rules.append({"card_id": cid, "trigger": t, "operations": ops})
        if words:
            self.extra["intrinsic_keyword_defs"].append([cid, sorted(words)])
        if modes:
            self.extra["play_modes"].append([cid, modes])
        if listen:
            self.extra["listener_defs"].append([cid, [{"card_id": cid, **x} for x in listen]])
        if passive:
            self.extra["passives"].append([cid, [{"card_id": cid, "amount": 0, "keyword": None, "threshold": None, **p}
                                                 for p in passive]])
        if act is not None:
            self.extra["activation_defs"].append([cid, {"card_id": cid, "cost": act}])

    def follower(self, cid, name, cost, atk, hp, words=(), tribe="", modes=(), listen=(), passive=(), act=None,
                 shrink=False, boosted=False, **triggers):
        """words は出た時から持つ能力。後から得る能力はここに書かない。"""
        self._card(cid, name, "随从", cost, atk, hp, words, tribe, (), shrink or boosted)
        if modes and "fanfare" not in triggers:
            triggers["fanfare"] = []
        passive = list(passive) + ([{"kind": "spellboost_cost_reduction", "amount": 1}] if shrink else [])
        self._rest(cid, words, triggers, list(modes), listen, passive, act)

    def spell(self, cid, name, cost, *ops, modes=(), shrink=False, boosted=False):
        self._card(cid, name, "法术", cost, None, None, (), "", (), shrink or boosted)
        passive = [{"kind": "spellboost_cost_reduction", "amount": 1}] if shrink else []
        self._rest(cid, (), {"play": list(ops)}, list(modes), (), passive, None)

    def amulet(self, cid, name, cost, listen=(), act=None, **triggers):
        self._card(cid, name, "护符", cost, None, None, (), "", (), False)
        self._rest(cid, (), {"play": [], **triggers}, [], listen, (), act)

    def crest(self, name, source, *triggers, countdown=None, last_words=()):
        self.extra["emblem_defs"].append([name, {
            "emblem_id": name, "source_card_id": source, "stacking": "allow", "countdown": countdown,
            "triggers": list(triggers), "on_expire": [], "last_words": list(last_words), "on_gain": [], "passives": []}])


def build():
    c = Cards()
    f, s = c.follower, c.spell

    # ---- トークン
    f(SNOWMAN, "氷雪のスノーマン", 1, 1, 1, tribe=SNOW)
    f(SNOW_KNIGHT, "スノーナイト", 1, 1, 3, [WARD], SNOW)
    f(WILD_SNOWMAN, "ワイルドスノーマン", 2, 2, 1, [STORM], SNOW)
    f(SNOW_ONION, "オニオン軍団（スノーマン）", 1, 1, 1, [RUSH], SNOW, attack=[boost()])
    can_attack = op("remove_attack_restriction", "self", restriction="cannot_attack", conditions=[OVERFLOW])
    f(SLEEPING_DRAGON, "大翼のドラゴン（眠れる逆鱗）", 5, 5, 5, [INTIMIDATE],
      listen=[on("max_mana_changed", can_attack), on("turn_started", can_attack)])
    c.amulet(EIRA_PRAYER, "エイラの祈祷", 5,
             listen=[on("leader_healed", buff(1, 1, "all_own_units"), turn_scope="owner_turn")])
    crystal = [op("destroy", "self"), hit(3)]
    c.amulet(FILLANE_CRYSTAL, "結晶：銀氷の祝祭・フィルレイン", 2, act=0, activate=crystal)

    # ---- ニュートラル
    f(11101110, "配達のミニゴブリンメイジ", 3, 2, 2,
      last_words=[op("draw_filtered", amount=1, deck_filter={"card_type": "随从", "costs": [2]})])
    s(11101310, "護衛任務", 1, op("buff_hand_card", "own_hand", 0, 2, requires_target=True, hand_filter={"card_type": "随从"}))
    f(11102110, "チャリティーセラフ・ロッソ", 6, 4, 4, fanfare=summon(11161120, 11161120),
      evolve=[kw(BARRIER, "own_unit", exclude_source=True)])
    s(11102310, "キューピッドストライク", 1, hit(1, "enemy_unit_or_leader", requires_target=True))
    f(11103110, "メチャカワサンタ・フィーナ", 3, 2, 2, fanfare=[hit(3)], evolve=[hit(3)],
      modes=[enhance(5, *summon(11101110))])
    c.crest("set11_lazy_snack", 11103310, trig("attack_declared", heal(1), turn_scope="owner_turn", once_per_turn=True), countdown=4)
    s(11103310, "怠惰なつまみ食い", 2, op("choose_one", choose_one_options=[
        {"option_id": "summon", "label": "召唤2个雪人", "operations": summon(SNOWMAN, SNOWMAN)},
        {"option_id": "crest", "label": "获得纹章", "operations": [crest("set11_lazy_snack")]}]))
    neutral = {"class_id": 0}
    twelve = compare(expr("add", values=[expr("controller_hand_count", card_filter=neutral),
                                         expr("controller_deck_count", card_filter=neutral)]), ">=", const(12))
    c.crest("set11_alice", 11104110, trig("follower_evolved", buff(1, 1, "all_own_units"), op("restore_evolution_points", amount=1),
                                          cls=0, turn_scope="owner_turn", once_per_turn=True))
    f(11104110, "ワンダーフェスタ・アリス", 5, 3, 4, fanfare=[op("transform", "enemy_unit", card_id=SNOWMAN)],
      evolve=[when(twelve, crest("set11_alice"))])
    step = lambda n, *ops: when(cond("listener_activation_count_equals", n), *ops)
    f(11104120, "慈憐の祝福・ガブリエル", 3, 3, 3, listen=[on(
        "card_played", step(1, kw(RUSH, "event_source")), step(2, kw(WARD, "event_source"), kw(BARRIER, "event_source")),
        step(3, buff(3, 3, "event_source")), follower=True, source_relation="other", max_activations=3)])

    # ---- エルフ
    others = expr("subtract", values=[expr("controller_board_count"), const(1)])
    f(11111110, "ドレスアップエルフ", 2, 1, 1, fanfare=add(FAIRY, FAIRY),
      evolve=[buff(0, 0, amount_expr=others, secondary_expr=others)])
    f(11111120, "フラッシートレント", 9, 9, 12, [RUSH], last_words=[face(6)])
    c.crest("set11_scales", 11111310, trig("turn_end", buff(0, -5, "all_enemy_units"), turn_scope="owner_turn"), countdown=2)
    s(11111310, "鱗粉の散布", 7, crest("set11_scales"))
    f(11112110, "真冬のリーフマン", 3, 2, 3, fanfare=[kw(BARRIER, "own_unit", exclude_source=True)])
    f(11112120, "レインディアマドモアゼル", 1, 1, 1, modes=[enhance(2, *summon(SNOWMAN))])
    s(11112310, "巡る教え", 3, hit(4, requires_target=True), op("draw_filtered", amount=1, deck_filter={"card_type": "法术"}))
    f(11113110, "アイスハレーション・リリィ", 3, 1, 3, fanfare=summon(SNOWMAN), evolve=add(WILD_SNOWMAN, SNOW_KNIGHT),
      listen=[on("follower_summoned", buff(1, 0, "event_source"), kw(RUSH, "event_source"), tribe=SNOW)])
    s(11113310, "聖樹の彩り", 1, op("return_to_hand", "own_board", requires_target=True),
      op("draw", amount=1, conditions=[cond("controller_combo_at_least", 3)]))
    c.crest("set11_lene", 11114110, countdown=2, last_words=made("summon", SNOWMAN, EVOLVE, kw(STORM)))
    f(11114110, "イルミネーションスミス・レーネ", 4, 2, 2, fanfare=made("summon", SNOWMAN, EVOLVE), evolve=[crest("set11_lene")],
      super_evolve=[op("reduce_countdown", "all_own_emblems", 2, emblem_id="set11_lene")])
    f(11114120, "キレイの女王・ピアシィ", 5, 2, 2, fanfare=[draw(2), mana(2)],
      listen=[on("card_played", hit(2, "random_enemy_unit"), source_relation="other")])

    # ---- ロイヤル
    f(11121110, "ドネーションシーフ", 2, 1, 4, fanfare=add(BOOTS, NECKLACE) + add(COIN, target="enemy_leader"))
    f(11121120, "贈呈の武闘家", 5, 6, 6, fanfare=[draw(1), op("draw", "enemy_leader", 1), heal(2, "all_leaders")])
    s(11121310, "武具の鑑定", 1, draw(1), modes=[enhance(2, *add(DAGGER))])
    f(11122110, "浮遊の斥候", 2, 1, 2, fanfare=summon(SNOWMAN), modes=[enhance(3, *summon(SNOWMAN))])
    knight = lambda: made("summon", SNOW_KNIGHT, EVOLVE)
    f(11122120, "ブリザードセイバー・ルシウス", 5, 1, 2, [BANE], fanfare=knight(), modes=[enhance(7, *knight())],
      listen=[on("follower_summoned", draw(1), tribe=SNOW)])
    s(11122310, "密やかな侵入", 7, op("destroy", "enemy_unit", requires_target=True), *summon(NINJA))
    f(11123110, "銀世界の烈火・ティナ", 3, 3, 3, [RUSH], modes=[
        enhance(4, mana(1), *add(SNOW_KNIGHT)), enhance(6, mana(3), *add(SNOW_KNIGHT, WILD_SNOWMAN))])
    big = lambda: made("summon", SNOWMAN, EVOLVE)
    s(11123310, "モニカの試食", 1, *summon(SNOWMAN), modes=[
        enhance(3, *big(), instead=True),
        enhance(5, *big(), *big(), buff(1, 1, "all_own_units", board_filter=SNOW_F), instead=True)])
    f(11124110, "霜天の迅雷・アルベール", 5, 3, 5, [STORM], "雷维翁", passive=[{"kind": "ignores_ward"}],
      attack=[op("damage_unit", "all_enemy_units", amount_expr=expr("source_attack"),
                 conditions=[cond("source_attack_ability_granted")])],
      modes=[enhance(9, *summon(WILD_SNOWMAN, SNOW_KNIGHT), op("grant_attack_ability", "self"))])
    c.crest("set11_lecia_nano", 11124120,
            trig("follower_summoned", op("increase_countdown", "emblem_self", 1), tribe=SNOW),
            trig("turn_end", op("damage_unit", "random_enemy_unit", amount_expr=expr("emblem_countdown")), turn_scope="owner_turn"),
            countdown=2)
    f(11124120, "トワイライトギフト・リーシャ＆ナノ", 1, 1, 1, [BANE], evolve=summon(SNOWMAN), modes=[enhance(4, crest("set11_lecia_nano"))])

    # ---- ウィッチ
    boosts = expr("source_spellboost_count")
    f(11131110, "スピリットチャーマー", 2, 1, 1, boosted=True, fanfare=[repeat(boosts, *summon(SNOWMAN))], last_words=[boost()])
    snowmen = expr("controller_board_count", board_filter=SNOW_F)
    f(11131120, "雪像の魔女", 4, 2, 3, fanfare=summon(SNOWMAN, SNOWMAN), evolve=summon(SNOW_KNIGHT),
      turn_end=[boost(0, amount_expr=snowmen)])
    s(11131310, "ミラージュストライク", 7, op("destroy", "enemy_unit", requires_target=True), shrink=True)
    f(11132110, "グロリアスウィッチ", 8, 4, 4, fanfare=summon(WILD_SNOWMAN, WILD_SNOWMAN, SNOW_KNIGHT, SNOW_KNIGHT),
      super_evolve=[buff(1, 1, "all_own_units", board_filter=SNOW_F)])
    f(11132120, "凍空のマジックオウル", 2, 1, 1, fanfare=[draw(1), boost()], evolve=[draw(1), boost()])
    s(11132310, "マリンウォーク", 3, op("grant_ignores_ward", "own_unit", requires_target=True), shrink=True)
    f(11133110, "スターリープリンセス・メルヴィ", 1, 1, 1, last_words=[op("add_earth_sigils", amount=1)],
      super_evolve=[op("earth_rite", amount=2, earth_rite_operations=[draw(2), heal(2)])])
    s(11133310, "綿雪の導き", 2, when(cond("source_spellboost_count_at_least", 5), *summon(WILD_SNOWMAN), other=summon(SNOW_KNIGHT)),
      boosted=True)
    c.crest("set11_bergent", 11134110, trig("attack_declared", buff(1, 0, "event_source"), tribe=SNOW),
            trig("turn_start", *summon(SNOW_ONION), turn_scope="owner_turn"), countdown=3)
    f(11134110, "壊滅の祭典・バーゼント", 6, 5, 5, fanfare=summon(SNOW_ONION, SNOW_ONION, SNOW_ONION), evolve=[crest("set11_bergent")])
    f(11134120, "極夜の軌跡・ドロシー", 12, 6, 6, shrink=True,
      fanfare=[op("return_to_deck", "all_own_hand"), draw(6), boost(6)])

    # ---- ドラゴン
    f(11141110, "フロストドラゴン", 9, 9, 9, [WARD], fanfare=[
        op("select_targets", "enemy_unit", target_key="set11_frost", target_count=2),
        hit(9, "previous_target", target_key="set11_frost"), draw(2)])
    f(11141120, "海底のマーメイド", 4, 1, 1, fanfare=summon(ORCA, ORCA),
      evolve=[buff(0, 2, "all_own_units", board_filter={"tribe_name": "海洋"})])
    sleeping = made("summon", SLEEPING_DRAGON, op("add_attack_restriction", restriction="cannot_attack", conditions=[no(OVERFLOW)]))
    s(11141310, "眠れる逆鱗", 3, *sleeping)
    f(11142110, "竜飾の作り手", 6, 6, 5, fanfare=[op("change_max_mana", amount=1)], evolve=[op("change_max_mana", amount=1)])
    f(11142120, "冬空の読み手・ゼル", 2, 2, 2, [WARD], fanfare=[when(OVERFLOW, draw(1))], evolve=[hit(2)])
    s(11142310, "大着地", 10, *summon(DRAGON), op("damage_unit", "all_enemy_units", 5), face(5))
    f(11143110, "冬空の乗り手・エイファ", 3, 3, 3, [RUSH], fanfare=[when(OVERFLOW, *summon(WILD_SNOWMAN))])
    s(11143310, "絆の贈り物", 3, op("change_cost", "own_hand", 2, mode="subtract", requires_target=True))
    f(11144110, "伝説の鳳凰・ほーちゃん", 7, 5, 5, fanfare=[
        op("change_deck_cost", amount=5, mode="set", deck_filter={"cost_min": 6}),
        when(compare(expr("source_cost"), "<=", const(5)), hit(5, "all_enemy_units"))])
    f(11144120, "銀氷の祝祭・フィルレイン", 4, 4, 4, fanfare=[*summon(FILLANE_CRYSTAL), when(OVERFLOW, *summon(FILLANE_CRYSTAL))],
      evolve=summon(FILLANE_CRYSTAL), act=0, activate=crystal,
      modes=[{"mode_id": "crystallize_2", "mode_type": "crystallize", "cost": 2, "resulting_card_type": "护符", "operations": [],
              "replace_base_operations": False}])

    # ---- ナイトメア
    f(11151110, "雪玉の悪童", 7, 7, 2, [RUSH], fanfare=[self_hit()], last_words=[face(5)])
    f(11151120, "氷洞の怪物", 6, 2, 12, [WARD], fanfare=[op("destroy", "enemy_unit")])
    s(11151310, "ソードポゼッション", 1, hit(4, requires_target=True), self_hit())
    f(11152110, "ディザイアスパイダー", 2, 1, 4, [WARD], fanfare=[self_hit()],
      evolve=[op("add_attack_restriction", "enemy_unit", restriction="cannot_attack", duration="until_end_of_opponent_turn")])
    f(11152120, "見習いサンタ・アルミナ", 3, 1, 2, fanfare=[when(HURT, draw(2), other=[draw(1)])], evolve=summon(11161120))
    s(11152310, "怪物の復活", 3, op("reanimate", amount=7), self_hit(3))
    f(11153110, "ウィッシュツインズ・ニルム＆ヘイヴ", 4, 2, 6, [STORM], attack=[self_hit(), when(
        cond("attack_target_exists"), op("grant_attacks_per_turn", "self", 2, duration="until_end_of_turn"))])
    s(11153310, "番犬の雪遊び", 2, when(HURT, *summon(WILD_SNOWMAN), other=summon(SNOW_KNIGHT)))
    both = face(1, "all_leaders")
    c.crest("set11_vampy", 11154110, trig("leader_damaged", *made("summon", BAT, kw(RUSH)), turn_scope="owner_turn"), countdown=3)
    f(11154110, "月夜の吸血姫・ヴァンピィ", 5, 4, 4, fanfare=[crest("set11_vampy"), both], evolve=[both], super_evolve=[both])
    f(11154120, "聖夜の獄炎・ケルベロス", 2, 2, 2, fanfare=[self_hit(), *add(COCO)], evolve=[self_hit(), *add(MIMI)])

    # ---- ビショップ
    f(11161110, "雪上の快走者", 8, 5, 5, [STORM], fanfare=summon(SNOW_KNIGHT, SNOW_KNIGHT))
    f(11161120, "輝光のトナカイ", 3, 2, 4, [RUSH], modes=[enhance(6, buff(2, 2), kw(STORM))],
      passive=[{"kind": "non_intrinsic_keyword", "keyword": STORM}])
    s(11161310, "聖泉の恵み", 1, heal(1), modes=[enhance(3, draw(2))])
    f(11162110, "クリエイショントレーダー", 4, 3, 3, fanfare=[heal(1)],
      listen=[on("leader_healed", hit(3, "random_enemy_unit"), turn_scope="owner_turn")])
    f(11162120, "聖槌の僧侶", 6, 4, 5, fanfare=[op("banish", "all_enemy_units", conditions=[cond("target_health_at_most", 3)])])
    s(11162310, "天下る天罰", 2, op("destroy", "random_any_unit", candidate_extreme="highest_attack"))
    f(11163110, "祝宴の踊り手・ユニコ", 2, 2, 2, modes=[enhance(6, op("super_evolve_unit", "self"))],
      turn_end=[when(cond("source_evolved"), heal(2), other=[heal(1)])])
    c.crest("set11_sweets", 11163310, trig("turn_end", draw(1), heal(1), turn_scope="owner_turn"), countdown=3)
    s(11163310, "淑女の製菓", 3, op("return_to_deck", "own_hand", requires_target=True), crest("set11_sweets"))
    f(11164110, "聖冬の祈り・エイラ", 5, 5, 5, [WARD], evolve=summon(EIRA_PRAYER), super_evolve=[heal(3)])
    f(11164120, "白雪の翼・アイテール", 3, 2, 3, [WARD], evolve=[hit(2)],
      fanfare=[op("draw_filtered", amount=1, deck_filter={"card_type": "随从", "cost_min": 5})])

    # ---- ネメシス
    f(11171110, "フェスティバルパピー", 1, 1, 1, [WARD], fanfare=[buff(0, 0, secondary_expr=expr(
        "controller_entered_follower_distinct_count", card_filter={"card_type": "随从", "tribe_name": "创造物"}))])
    f(11171120, "休息の機構士", 3, 2, 3, [WARD], fanfare=add(MYSTIC), evolve=summon(SNOW_KNIGHT))
    s(11171310, "脅威の発掘", 7, *summon(RADIANT, ANCIENT, MYSTIC))
    f(11172110, "氷塊の人形師", 4, 3, 3, [AURA], fanfare=summon(PUPPET_EX) + add(PUPPET_EX),
      evolve=[kw(WARD, "all_own_units", board_filter={"tribe_name": "人偶"})])
    f(11172120, "デヴォーション・ジャスパー", 2, 1, 1, fanfare=made("add_card", CASTLE, kw(BARRIER)),
      super_evolve=[op("summon_hand_copy", "own_hand", hand_filter={"card_type": "随从", "cost_max": 5, "tribe_name": "创造物"})])
    s(11172310, "人形の増産", 2, *add(PUPPET, PUPPET, PUPPET))
    f(11173110, "プレジャーコネクター・ラズリ", 2, 2, 2, [WARD], modes=[enhance(4, EVOLVE), enhance(
        10, EVOLVE, op("draw_filtered", amount=1, deck_filter={"card_type": "随从"}, candidate_extreme="highest_cost", target_key="set11_lazuli"),
        op("change_cost", "previous_target", 0, mode="set", duration="until_end_of_turn", target_key="set11_lazuli"))])
    mine, theirs = expr("controller_health"), expr("opponent_health")
    s(11173310, "イノセントショッピング", 2, when(compare(mine, ">", theirs), face(2), other=[when(compare(mine, "<", theirs), heal(3))]))
    c.crest("set11_orchis_zwei", 11174110, trig("follower_summoned", kw(STORM, "self"), kw(WARD, "self"), tribe="人偶"))
    f(11174110, "ウィンターハート・オーキス＆ツヴァイ", 9, 5, 5, fanfare=[crest("set11_orchis_zwei"), *summon(LLOYD, VICTORIA)],
      super_evolve=made("add_card", PUPPET_EX, kw(BANE)) + made("add_card", PUPPET, kw(BANE)))
    f(11174120, "静寂を齎す者・ヴィズヤ", 10, 15, 15, [AURA], fanfare=[op("discard", "all_own_hand")],
      turn_end=[op("destroy", "all_enemy_units")], last_words=summon(11174120))
    return c


def seal(bundle):
    """swb-core と同じ決まりでデータ全体の指紋を付け直す。"""
    body = {k: v for k, v in bundle.items() if k not in ("format", "upstream", "upstream_commit", "rules_sha256")}
    text = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    bundle["rules_sha256"] = hashlib.sha256(text.encode()).hexdigest()


def extend(bundle):
    c = build()
    known = {x["card_id"] for x in bundle["cards"]}
    clash = known & {x["card_id"] for x in c.cards}
    if clash:
        raise ValueError(f"すでに入っているカードです: {sorted(clash)}")
    bundle["cards"] += c.cards
    bundle["rules"] += c.rules
    for key, rows in c.extra.items():
        bundle[key] += rows
    plain = {r["card_id"] for r in c.rules} | {row[0] for k, rows in c.extra.items() if k != "emblem_defs" for row in rows}
    bundle["vanilla_card_ids"] += [x["card_id"] for x in c.cards if x["card_id"] not in plain]
    seal(bundle)
    return bundle


if __name__ == "__main__":
    src, dst = sys.argv[1:3]
    with open(src, encoding="utf-8") as fh:
        data = json.load(fh)
    extend(data)
    with open(dst, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, separators=(",", ":"))
    print(f"{len(data['cards'])} 枚を書き出しました: {dst}")
