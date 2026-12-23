"""第11弾の14デッキと、それぞれのルールBotの方針。

Plan の数値がデッキごとの動かし方。書いていない項目は土台（rulebot.py）の標準で動く。
"""
from collections import Counter


class Plan:
    face = 0.8          # 相手リーダーへの1点の重み。大きいほど顔を殴る
    care = 0.9          # 自分のフォロワーを失うのを嫌う度合い
    pain = 0.5          # 自分のリーダーが受ける1点の重み
    crest = 4.0         # クレスト（紋章）を得る価値
    boost = 0.6         # スペルブースト1回の価値
    floor = 0.6         # これ以下の点数のカードは使わず持っておく
    evolve_price = 3.0  # 進化権を使う基準。高いほど温存する
    super_price = 4.5   # 超進化権を使う基準
    keep_cost = 3       # マリガンで残すコストの上限
    keep = ()           # コストに関係なく残すカード（1枚だけ）
    toss = ()           # コストが軽くても戻すカード
    order = {}          # 使う順番。小さいほど先（標準は5）
    value = {}          # カードを使う点数への加点
    evolve = {}         # 進化先への加点
    super_evolve = {}   # 超進化先への加点
    option = {}         # 選択肢への加点
    activate = {}       # 起動への加点
    hurts = ()          # 自分のリーダーを傷つけるカード（「傷ついていれば」の前に使う）

    def mulligan_returns(self, v):
        back, seen = [], Counter()
        for i, cid in enumerate(v.hand):
            seen[cid] += 1
            fine = (v.book.card[cid]["cost"] <= self.keep_cost and cid not in self.toss) or cid in self.keep
            if not fine or seen[cid] > (1 if cid in self.keep else 2):
                back.append(i)
        return back

    def adjust(self, v, slot, mode, cost):
        """カードを使う点数への加点。条件つきの温存はデッキごとに上書きする。"""
        return self.value.get(v.hand[slot], 0)

    def keep_value(self, v, slot):
        """手札から戻す・捨てるとき、残したい順。いま重すぎる札から手放す。"""
        cost = v.cost(slot)
        return v.book.card[v.hand[slot]]["cost"] - 1.5 * max(cost - v.me["max_pp"] - 1, 0) + self.value.get(v.hand[slot], 0)

    def use_extra(self, v):
        return True

    def attack_bonus(self, v, attacker, target):
        return 0.0

    def will_hurt(self, v):
        """このターン、先に自傷カードを使えそうなら1。"""
        return int(any(c in self.hurts and v.cost(i) < v.pp for i, c in enumerate(v.hand)))


def snowmen(v):
    return sum(1 for u in v.mine if v.book.card[u["card"]]["tribe_name"] == "雪人")


def has(v, *ids):
    return any(c in ids for c in v.hand)


def on_board(v, cid):
    return any(u["card"] == cid for u in v.me["board"])


# ==================== エルフ ====================
class ElfSnow(Plan):
    """横に並べて顔を殴る。リリィを置いてからスノーマンを出す。"""
    face, care = 1.0, 0.7
    keep = (11113110, 11114110)
    order = {11104120: 1, 11113110: 1, 11114120: 2, 10811130: 3, 11112120: 6}
    evolve = {11113110: 2.5, 11114110: 2.0, 11111110: 1.0}
    super_evolve = {11114110: 4.0}

    def adjust(self, v, slot, mode, cost):
        cid = v.hand[slot]
        if cid == 11112120:  # エンハンスでスノーマンを付けて使いたい
            return 0.5 if mode != "normal" else (-1.5 if v.turn >= 2 else 0)
        if cid == 11113310:  # コンボ3で1枚引けるときに使う
            return 1.5 if v.me.get("cards_played_this_turn", 0) >= 2 and v.mine else -3
        if cid == 10814110:  # 並んでいるほど強い
            return 1.0 * len(v.mine)
        return 0


class ElfControl(Plan):
    """除去と手札補充で耐え、鱗粉と大型で勝つ。"""
    face, care, crest = 0.55, 1.0, 5.0
    keep = (10913110, 11112310, 10914110)
    order = {11114120: 1, 10911110: 7, 10713310: 7, 10914110: 6}
    evolve = {10913110: 1.0, 11114120: 0.5}

    def adjust(self, v, slot, mode, cost):
        cid = v.hand[slot]
        if cid == 11111310:  # 相手の場が2体以上、または次に並びそうな終盤
            return 3.0 * len(v.foes) - 2.0
        if cid == 11111120:
            return 3.0
        return 0


# ==================== ロイヤル ====================
class RoyalSnow(Plan):
    """ルシウスやリーシャ＆ナノを先に置き、スノーマンを出すたびに得をする。"""
    face, care = 1.0, 0.75
    keep = (11122110, 11124120, 11123110)
    order = {11124120: 1, 11104120: 1, 11122120: 2, 11123110: 2, 11123310: 6, 11122110: 6, 10724120: 8}
    evolve = {11124120: 0.5, 11123110: 1.0}
    super_evolve = {10624110: 3.0, 10724120: 1.0}

    def adjust(self, v, slot, mode, cost):
        cid = v.hand[slot]
        if cid == 11124120 and mode == "normal":  # クレストの付く4コストまで待つ
            return -1.5 if v.turn < 4 else -2.5
        if cid == 11122120 and mode == "normal":
            return 1.0
        if cid == 11124110 and mode == "enhance_9":
            return 3.0
        if cid == 11123310 and mode == "enhance_5":
            return 1.0 + 0.8 * snowmen(v)
        return 0


class RoyalMid(Plan):
    """1枚ずつ強いカードで場を取り、アルベールの疾走で詰める。"""
    face, care = 0.8, 0.95
    keep = (11121110, 10823110, 11022110)
    order = {10822110: 1, 11021120: 1, 11121310: 3, 10823110: 4}
    evolve = {10823110: 2.5, 11024120: 1.0, 10923110: 2.0}
    super_evolve = {11024120: 1.0, 10821110: 3.0, 10724120: 1.0}

    def adjust(self, v, slot, mode, cost):
        cid = v.hand[slot]
        if cid == 11121310:
            return 0.3
        if cid == 11124110 and mode == "enhance_9":
            return 3.0
        return 0


# ==================== ウィッチ ====================
class WitchBoost(Plan):
    """呪文でスペルブーストを貯め、軽くなったドロシーで手札を入れ替えて押し切る。"""
    face, care, boost = 0.75, 1.0, 1.1
    keep = (11134120, 11132120, 10831110)
    keep_cost = 2
    toss = (11132310, 11131310)
    order = {10031310: 1, 10833310: 2, 11132120: 3, 10831110: 3, 10832310: 4, 11133310: 6, 11131110: 7, 11134120: 9}
    evolve = {11132120: 2.0, 10831110: 1.0, 11131120: 1.0}

    def adjust(self, v, slot, mode, cost):
        cid = v.hand[slot]
        boost = v.info[slot].get("spellboost", 0)
        if cid == 11134120:  # 手札を使い切ってから。軽くなるほどよい
            return 6.0 if cost <= 6 else 2.0
        if cid == 11131110:  # 2体以上のスノーマンを出せるまで持つ
            return 0.0 if boost >= 1 else -1.5
        if cid == 11133310 and boost < 5:
            return -0.5
        if cid == 10832110 and cost > 3:
            return -3.0
        if cid == 11132310:
            return -1.0
        if v.book.card[cid]["card_type"] == "法术":
            return 0.6
        return 0

    def keep_value(self, v, slot):
        return 30 if v.hand[slot] == 11134120 else super().keep_value(v, slot)


class WitchEarth(Plan):
    """土の印を貯めながら場を取り、バーゼントとグロリアスウィッチの展開で勝つ。"""
    face, care, crest = 0.8, 0.9, 5.0
    keep = (10732120, 10731120, 10732110)
    order = {10732120: 1, 11031120: 2, 10731120: 2, 10733310: 4, 11032120: 3, 10734110: 6}
    evolve = {11134110: 3.0, 11131120: 0.5, 10734110: 2.0, 11032120: 1.0}
    super_evolve = {11132110: 4.0, 10734120: 4.0, 10732110: 1.5, 11133110: 0.5}
    option = {"sigils": 0.5}

    def adjust(self, v, slot, mode, cost):
        cid = v.hand[slot]
        if cid == 11133110:
            return 0.5
        if cid == 11034120:
            return 1.0 if v.foes else -1.0
        return 0


# ==================== ドラゴン ====================
class DragonRamp(Plan):
    """最大PPを早く増やし、9コスト以上の大型と全体除去で勝つ。"""
    face, care = 0.7, 1.0
    keep = (10042310, 11142120)
    toss = (11143310, 10041310)
    order = {10042310: 1, 11041310: 2, 11142110: 2, 11144110: 3}
    evolve = {11142110: 3.5, 11142120: 1.0}
    super_evolve = {10744110: 4.0, 10844120: 2.0, 10744120: 4.0}
    super_price = 5.0

    def adjust(self, v, slot, mode, cost):
        cid = v.hand[slot]
        if cid == 10844120 and mode != "normal":  # アクセラレートで増やすのは7ターン目まで
            return 1.0 if v.me["max_pp"] < 7 else -5.0
        if cid == 10042310:
            return 1.5
        if cid == 11144110:  # 山札を軽くするのは早いほどよい
            return 3.0
        if cid == 11143310:
            return 1.0 if any(v.book.card[c]["cost"] >= 7 for c in v.hand) else -9
        if cid == 11142310:
            return 2.0
        return 0


class DragonCrystal(Plan):
    """オルカとフィルレインの結晶で場を取り、眠れる竜を覚醒で起こす。"""
    face, care = 0.95, 0.8
    keep = (10841130, 11141310, 11144120, 11141120)
    order = {11141120: 2, 11144120: 3, 10941310: 2, 10741120: 6}
    evolve = {10841130: 2.0, 11141120: 2.0, 11144120: 2.0}
    super_evolve = {11044120: 3.0}

    def adjust(self, v, slot, mode, cost):
        cid = v.hand[slot]
        if cid == 11141310:  # 次のターンから動ける6〜7ターン目が一番強い
            return 0.5 if v.me["max_pp"] >= 6 else -3.0
        if cid == 10741120 and not v.mine:
            return -2.0
        if cid == 11143110 and v.me["max_pp"] < 7 and not v.foes:
            return 0.0
        return 0


# ==================== ナイトメア ====================
class NightmareAggro(Plan):
    """自分のリーダーを傷つけながら速く攻める。自傷してから番犬の雪遊び・アルミナを使う。"""
    face, care, pain, crest = 1.25, 0.55, 0.25, 5.0
    keep = (11154120, 11153110, 10951110)
    order = {11154110: 1, 11154120: 2, 11152110: 2, 11151310: 2, 10051120: 2, 10951110: 2, 10952310: 3, 11153310: 7, 11152120: 7}
    evolve = {11154120: 1.5, 11154110: 1.5, 11152120: 1.5}
    super_evolve = {11154110: 3.0}
    hurts = (11154120, 11152110, 11151310, 10051120, 10951110, 11154110, 10952310)

    def adjust(self, v, slot, mode, cost):
        if v.hand[slot] == 11151310 and v.me["hp"] <= 3:
            return -5
        if v.hand[slot] == 11153110:
            return 1.0
        return 0


class NightmareRevive(Plan):
    """雪玉の悪童を先に倒させ、怪物の復活で3ターン目以降に何度も出す。"""
    face, care, pain = 0.85, 0.7, 0.35
    keep = (10951120, 10051310, 11152310, 10751120)
    order = {10051310: 1, 11152310: 7, 10752110: 2}
    evolve = {10751120: 1.0, 10752110: 2.5, 11054120: 0.5}
    super_evolve = {10954110: 3.0}
    crest = 3.0

    def adjust(self, v, slot, mode, cost):
        cid = v.hand[slot]
        if cid == 11152310:  # 6コスト以上が墓地にあるときだけ
            top = max((v.book.card[d["card"]]["cost"] for d in v.me.get("destroyed", [])
                       if v.book.is_follower(d["card"]) and v.book.card[d["card"]]["cost"] <= 7), default=0)
            return 3.0 if top >= 6 else -20.0
        if cid == 11151110:
            return 2.0
        if cid == 10952110 and mode != "normal":
            return 1.0
        return 0

    def attack_bonus(self, v, attacker, target):  # 悪童は相打ちにして破壊時の5点を出す
        return 6.0 if attacker["card"] == 11151110 and target.get("zone") == "board" else 0.0


# ==================== ビショップ ====================
class BishopHeal(Plan):
    """クリエイショントレーダーやエイラを置いてから回復し、回復のたびに得をする。"""
    face, care, crest = 0.7, 1.0, 5.0
    keep = (10961110, 11163110, 10962110, 11164120)
    order = {11162110: 1, 11164110: 1, 10963110: 2, 10961110: 2, 11161310: 8, 10864120: 6}
    evolve = {11164110: 4.0, 10964110: 4.0, 11163110: 0.5}
    super_evolve = {11164110: 2.0}

    def healers(self, v):
        """自分の場にいる「回復したとき」の持ち主の数。"""
        return sum(1 for u in v.me["board"] if u["card"] in (11162110, 90064220, 10963110, 10961110))

    def adjust(self, v, slot, mode, cost):
        cid = v.hand[slot]
        if cid == 11161310:
            n = self.healers(v)
            return 1.5 * n if mode == "normal" else 0.5 + 1.5 * n
        if cid in (10864120, 10963110):
            return 1.5 * self.healers(v)
        return 0


class BishopDeer(Plan):
    """突進のトナカイで場を取り、後半は疾走で詰める。"""
    face, care = 0.95, 0.8
    keep = (11161120, 10863110, 11062110)
    order = {11164120: 2, 10762120: 6}
    evolve = {10863110: 0.5, 11062110: 1.0, 11064110: 2.5, 11102110: 0.5}
    super_evolve = {11064110: 2.0, 10864110: 3.0}

    def adjust(self, v, slot, mode, cost):
        cid = v.hand[slot]
        if cid == 11163110 and mode != "normal":
            return 1.0
        if cid == 11162310:  # 自分の最大攻撃力より大きい相手がいるとき
            mine = max((u["atk"] for u in v.mine), default=-1)
            return 0.5 if any(u["atk"] > mine for u in v.foes) else -9
        return 0


# ==================== ネメシス ====================
class NemesisPuppet(Plan):
    """人形で細かく取り、オーキス＆ツヴァイのクレストで人形を疾走させて決める。"""
    face, care, crest = 0.85, 0.8, 6.0
    keep = (10072210, 10071120, 11172110)
    order = {11174110: 1, 11172310: 2, 10071120: 2, 10972120: 1, 10974120: 1, 90071110: 7, 90071120: 6}
    evolve = {11172110: 1.0, 10874110: 2.0}
    super_evolve = {11174110: 5.0, 10974120: 3.0}

    def ready(self, v):
        """人形に疾走が付くか。"""
        return any("set11_orchis" in str(e.get("id") or e.get("emblem_id") or e) for e in v.me.get("emblems", []))

    def adjust(self, v, slot, mode, cost):
        cid = v.hand[slot]
        if cid in (90071110, 90071120):
            if self.ready(v):
                return 2.5
            if on_board(v, 10972120) or on_board(v, 10974120):
                return 2.0
            return 0.0 if v.foes else -2.5  # 相手がいなければ持っておく
        if cid == 11172310:  # 9ターン目以降は疾走の弾になる
            return 0.5 if self.ready(v) or v.foes else -1.0
        if cid == 11174110:
            return 4.0
        return 0


class NemesisArtifact(Plan):
    """種類の違うアーティファクトを出して条件を満たし、ヴィズヤで締める。"""
    face, care = 0.8, 0.95
    keep = (10771310, 10772110, 11172120, 10773110)
    order = {10774120: 1, 10773110: 2, 10771310: 2, 10772110: 3, 11171110: 7, 10773310: 7, 11174120: 9}
    evolve = {10774120: 2.0, 11171120: 0.5, 10772110: 0.5}
    super_evolve = {11172120: 1.0, 10774120: 3.0}

    def adjust(self, v, slot, mode, cost):
        cid = v.hand[slot]
        if cid == 11171110 and v.turn >= 2:  # 種類が増えるほど硬い
            kinds = {c for c in v.me.get("entered", []) if v.book.card[c]["tribe_name"] == "创造物"}
            return -1.5 if len(kinds) < 2 else 0.5
        if cid == 11174120:
            return 8.0
        if cid == 11173110 and mode == "enhance_10":
            return 6.0 if any(v.book.card[c]["cost"] >= 8 for c in v.me["deck"]) else 1.0
        return 0


def deck(text):
    """「番号x枚数」の並びを40枚のカード番号にする。"""
    out = []
    for part in text.split():
        cid, n = part.split("x")
        out += [int(cid)] * int(n)
    assert len(out) == 40 and max(Counter(out).values()) <= 3, (len(out), text)
    return out


# (名前, デッキ名, クラス番号, クラス, 方針, カード)
DECKS = [
    ("elf_snow", "スノーマン展開エルフ", 1, "エルフ", ElfSnow,
     "11111110x3 11112110x2 11112120x3 11113110x3 11113310x2 11114110x3 11114120x2 11103310x2 11104110x2 11104120x3 "
     "10811130x3 10814120x3 11012310x3 11013110x2 11014110x2 10814110x2"),
    ("elf_control", "鱗粉コントロールエルフ", 1, "エルフ", ElfControl,
     "11111120x3 11111310x3 11112310x3 11114120x2 10914110x3 10912310x3 10913310x3 10812310x2 10811110x2 10814110x3 "
     "10914120x3 10713310x3 10913110x3 10911110x2 10712120x2"),
    ("royal_snow", "スノーマンロイヤル", 2, "ロイヤル", RoyalSnow,
     "11122110x3 11122120x3 11123110x3 11123310x3 11124120x3 11124110x3 11121310x2 11104120x2 11103110x3 10021110x2 "
     "10824110x3 10724120x3 10921120x2 10624110x3 10721310x2"),
    ("royal_mid", "贈り物ミッドレンジロイヤル", 2, "ロイヤル", RoyalMid,
     "11121110x3 11121120x3 11122310x2 11124110x3 11121310x3 11021120x3 11024120x3 10823110x3 10822110x3 10724120x3 "
     "10822120x2 10721310x3 10923110x2 10821110x2 10823310x2"),
    ("witch_dorothy", "ドロシースペルウィッチ", 3, "ウィッチ", WitchBoost,
     "11134120x3 11131310x3 11131110x3 11132120x3 11133310x3 11132310x1 11131120x3 11102310x1 10031310x3 10831110x3 "
     "10832310x1 10833310x3 10832110x3 10932310x3 10632120x3 10933310x1"),
    ("witch_bergent", "バーゼント土ウィッチ", 3, "ウィッチ", WitchEarth,
     "11131120x3 11132110x2 11133110x3 11134110x3 11102110x2 10731120x3 10732120x3 10732110x3 10733310x3 10734110x3 "
     "11032120x2 10032110x3 11031120x3 10734120x1 11034120x2 10731110x1"),
    ("dragon_ramp", "ほーちゃんランプドラゴン", 4, "ドラゴン", DragonRamp,
     "11142110x3 11144110x3 11141110x3 11142310x2 11142120x3 11143110x3 11143310x1 10042310x3 11041310x3 10844120x3 "
     "10744110x3 10744120x2 10944120x3 10842120x2 10041310x3"),
    ("dragon_crystal", "フィルレイン結晶ドラゴン", 4, "ドラゴン", DragonCrystal,
     "11144120x3 11141120x3 11141310x3 11143110x3 11142120x2 11143310x1 10841130x3 10741110x3 10741120x3 10842110x3 "
     "10941310x3 10843110x3 10742110x2 11044120x3 10042120x2"),
    ("nightmare_vampy", "ヴァンピィ自傷アグロナイトメア", 5, "ナイトメア", NightmareAggro,
     "11154120x3 11153110x3 11154110x3 11152110x3 11151310x3 11153310x3 11152120x3 11151110x2 10051120x3 10851120x3 "
     "10951110x3 10952310x2 10852120x3 11051120x3"),
    ("nightmare_revive", "怪物の復活ナイトメア", 5, "ナイトメア", NightmareRevive,
     "11152310x3 11151110x3 11151120x3 10954110x3 10951120x3 10952110x3 10051310x3 10751120x3 10752110x3 10753310x3 "
     "10854120x2 11054120x3 10803310x2 10954120x3"),
    ("bishop_eira", "エイラ回復ビショップ", 6, "ビショップ", BishopHeal,
     "11164110x3 11163110x3 11162110x3 11164120x3 11163310x2 11161310x3 10961110x3 10962110x3 10963110x3 10964110x3 "
     "10864120x3 10862310x2 11002110x3 10861110x3"),
    ("bishop_deer", "トナカイ疾走ビショップ", 6, "ビショップ", BishopDeer,
     "11161120x3 11161110x3 11162120x3 11162310x2 11163110x3 11164120x3 11102110x3 11101110x2 10864110x3 10861120x2 "
     "10762120x1 10861110x3 10863110x3 11062110x3 11064110x3"),
    ("nemesis_orchis", "オーキス＆ツヴァイ人形ネメシス", 7, "ネメシス", NemesisPuppet,
     "11174110x3 11172110x3 11172310x3 11173110x3 11173310x2 11101310x2 10071120x3 10072210x3 11071310x3 10972120x3 "
     "10974120x3 10772310x2 10874110x3 10871120x2 10872310x2"),
    ("nemesis_vizya", "ヴィズヤアーティファクトネメシス", 7, "ネメシス", NemesisArtifact,
     "11174120x2 11172120x3 11171110x3 11171120x3 11171310x3 11173110x3 10772110x3 10773110x3 10774120x3 10773310x2 "
     "10872120x3 10873310x3 10771310x3 10774110x2 10873110x1"),
]


def load():
    """{名前: {title, class_id, class_name, cards, plan}}"""
    return {k: {"title": t, "class_id": c, "class_name": n, "cards": deck(d), "plan": p()} for k, t, c, n, p, d in DECKS}
