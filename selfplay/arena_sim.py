"""swb-core の対局を SV AiRENA 形式の state に変換して C# Bot に渡す検証用ハーネス。

SV AiRENA 接続（ArenaAdapter → LiveSpecBuilder → swb_ffi → ONNX）と同じ経路を、
実サーバーに繋がずにシミュレータ上で何百局も回して確かめるためのもの。

    python selfplay/arena_sim.py --core ../swb-core \
        --bot-a "arena:dotnet csharp/src/SwbAi.Cli/bin/Release/net8.0/swbai.dll stdio --bot policy --model bc_policy.onnx" \
        --bot-b "dotnet csharp/src/SwbAi.Cli/bin/Release/net8.0/swbai.dll stdio" \
        --games 105 --decks data/opponent_decks.json

bot の書き方は harness.py と同じ。先頭に arena: を付けた stdio Bot だけ、主フェーズとマリガンで
AiRENA 形式（decide_arena）を受け取る。効果の対象選びは従来どおり swb-core 形式（decide）で聞く。

AiRENA が返す項目のうち swb-core から作れないもの（相手のトークン手札など）は空にしている。
"""
from __future__ import annotations

import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as h  # noqa: E402
import swb_core as sc  # noqa: E402

CARDS = json.loads((Path(__file__).resolve().parent.parent / "data" / "cards.json").read_text(encoding="utf-8"))["cards"]
# swb-core が局面に置いたときに最初から持つキーワード（cards.json の kw は条件付きのものも含むので使わない）
INTRINSIC = {int(k): v for k, v in json.loads((Path(__file__).resolve().parent.parent / "data" / "swb_bundle.json")
                                              .read_text(encoding="utf-8"))["intrinsic_keyword_defs"]}
KW_BITS = {"守护": 1, "疾驰": 2, "突进": 4, "必杀": 8, "吸血": 16, "屏障": 32, "灵气": 128, "威慑": 256, "潜行": 512}
PLAY_KINDS = {"enhance": "PlayEnhanced", "accelerate": "PlayAsAccelerate", "crystallize": "PlayAsAmulet"}

CREST_NAMES = {v["id"]: ("信仰：" if v["kind"] == "faith" else "クレスト：") + k for k, v in json.loads(
    (Path(__file__).resolve().parent.parent / "data" / "crests.json").read_text(encoding="utf-8")).items()}

HISTORY: list[dict] = []
# 席ごとの登録デッキ（AiRENA はオープンデッキリスト制で、相手の initialDeck も返す）
DECKS: list[list[int]] = [[], []]


def card_info(cid: int) -> list[int]:
    return CARDS.get(str(cid), [0, 0, 0, 0, 0, 0])


def ref(cid: int) -> dict:
    return {"cardId": int(cid), "form": "base"}


def to_player(d: dict, is_me: bool, is_second: bool, turn: int, deck_list: list[int] | None = None) -> dict:
    uses = d.get("extra_pp_uses") or 0
    # swb-core は回数だけ持つ。前半（1～5ターン目）と後半のどちらで使ったかを推定する
    if uses >= 2:
        early = late = True
    elif uses == 1:
        late = d["turns_started"] >= 6 and not d.get("extra_pp_available") and not d.get("extra_pp_active")
        early = not late
    else:
        early = late = False
    board = []
    for b in d.get("board", []):
        if b["kind"] == "amulet":
            board.append({"type": "amulet", "card": ref(b["card"]), "countdown": b.get("countdown"),
                          "stackCount": b.get("clue_count") or b.get("stack") or 0, "actedThisTurn": b.get("activated", False), "keywords": 0})
            continue
        kw = 0
        for k in INTRINSIC.get(b["card"], []) + b.get("kw", []):
            kw |= KW_BITS.get(k, 0)
        for k in b.get("kw_removed", []):
            kw &= ~KW_BITS.get(k, 0)
        kw = kw & ~(32 | 512)
        if (b.get("barrier") or 0) > 0:
            kw |= 32
        if b.get("ambush"):
            kw |= 512
        board.append({
            "type": "follower", "card": ref(b["card"]), "attack": b["atk"], "maxDefense": b.get("max_hp") or b["hp"],
            "damage": (b.get("max_hp") or b["hp"]) - b["hp"], "isEvolved": b.get("evolved", False),
            "isSuperEvolved": b.get("super_evolved", False), "playedThisTurn": b.get("summoned_this_turn", False),
            "attacksThisTurn": 1 if b.get("attacked") else 0,
            "cantAttack": "cannot_attack" in b.get("attack_restrictions", []), "keywords": kw,
            "abilitiesLost": b.get("printed_abilities_removed", False), "lastWordLost": b.get("last_words_removed", False),
        })
    destroyed = d.get("destroyed", [])
    p = {
        "isSecond": is_second, "life": d["hp"], "maxLife": d.get("max_hp") or 20, "maxPp": d["max_pp"], "pp": d["pp"],
        "turnCount": d["turns_started"], "ep": d["evo"], "sep": d["super_evo"],
        "evolvedThisTurn": d.get("evolved_this_turn", False),
        "extraPpEarlyUsed": early, "extraPpLateUsed": late,
        "extraPpUsedThisTurn": bool(d.get("extra_pp_active") or d.get("extra_pp_pending")),
        "extraPpSpentThisTurn": bool(d.get("extra_pp_active") and not d.get("extra_pp_pending")),
        "attackedLeaderThisTurn": (d.get("follower_leader_attacks_this_turn") or 0) > 0,
        "attackedLeaderPrevTurn": (d.get("follower_leader_attacks_last_turn") or 0) > 0,
        "combo": d.get("cards_played_this_turn", 0), "rally": d.get("cooperation") or 0,
        "handCount": len(d.get("hand", [])) + (d.get("hand_hidden") or 0),
        "deckCount": d.get("deck_count", 0), "graveyardCount": d.get("shadows", 0),
        "banishedCount": len(d.get("banished", [])),
        "destroyedCountAtTurnStart": sum(1 for x in destroyed if x["turn"] < turn),
        "initialDeck": [ref(c) for c in sorted(deck_list or d.get("deck_list", []))],
        "destroyedFollowers": [ref(x["card"]) for x in destroyed],
        "publicSpent": [ref(c) for c in sorted(d.get("played", []))],
        "board": board, "crests": crests(d),
    }
    if is_me:
        hand = []
        for cid, hi in zip(d["hand"], d.get("hand_info", [])):
            info = card_info(cid)
            hand.append({"card": ref(cid), "boosts": hi.get("spellboost", 0),
                         "costModifier": (hi.get("cost") if hi.get("cost") is not None else info[0]) - info[0],
                         "tempCostDelta": 0,
                         "atkMod": (hi["atk"] - info[2]) if hi.get("atk") is not None else 0,
                         "defMod": (hi["hp"] - info[3]) if hi.get("hp") is not None else 0, "kwMod": 0,
                         "fusedThisTurn": bool(hi.get("fusion_used"))})
        p["hand"] = hand
        p["deck"] = [{"card": ref(c)} for c in sorted(d.get("deck", []))]
    return p


def crests(d: dict) -> list[dict]:
    """クレストと信仰。表にない名前のものは落とす。"""
    out = [{"definition": CREST_NAMES[e["id"]], "countdown": e.get("countdown"), "stage": 0, "faith": 0,
            "usedThisTurn": bool(e.get("once_per_turn_used"))} for e in d.get("emblems") or [] if e["id"] in CREST_NAMES]
    return out + [{"definition": CREST_NAMES[f["id"]], "stage": 0, "faith": f.get("value", 0), "usedThisTurn": False}
                  for f in d.get("faiths") or [] if f["id"] in CREST_NAMES]


def is_control(d: dict) -> bool:
    oid = str(d.get("option", {}).get("option_id", ""))
    return oid.endswith(":confirm") or oid.endswith(":cancel") or oid in ("confirm", "cancel")


def legal_actions(game, actions: list[int]) -> tuple[list[dict], list[int], str]:
    """swb-core の合法手を AiRENA の legalActions に直す。戻り値は (legalActions, 対応する swb-core の手, phase)。"""
    out, ids = [], []
    descs = [json.loads(sc.describe_action(game, a)) for a in actions]
    if descs and descs[0].get("type") == "choose" and str(descs[0]["option"].get("option_id", "")).startswith("mulligan:"):
        n = max(int(d["option_index"]) for d in descs).bit_length()
        return [{"actionType": "mulligan", "moveKind": None, "index": None, "cardId": None, "target": None,
                 "targetCardId": None, "choices": list(range(n)), "label": "マリガン"}], [-1], "mulligan"
    for a, d in zip(actions, descs):
        t = d.get("type")
        la = {"actionType": "move", "moveKind": None, "index": None, "cardId": None, "target": None, "targetCardId": None,
              "choices": None, "label": t}
        if t == "end_turn":
            la["actionType"] = "end_turn"
        elif t == "play":
            la.update(moveKind="Play", index=d["hand_slot"], cardId=d.get("card"))
        elif t == "play_special":
            la.update(moveKind=PLAY_KINDS.get(d.get("mode_type"), "Play"), index=d["hand_slot"], cardId=d.get("card"))
            if d.get("mode_cost") is not None:
                la["label"] = f"{d.get('mode_type')} {d['mode_cost']}"
        elif t == "begin_fusion":
            la.update(moveKind="Fuse", index=d["hand_slot"], cardId=d.get("card"))
        elif t == "attack":
            tg = d["target"]
            if tg.get("zone") == "leader":
                la.update(moveKind="AttackLeader", index=d["attacker_slot"], cardId=d.get("attacker"))
            else:
                la.update(moveKind="Attack", index=d["attacker_slot"], cardId=d.get("attacker"), target=tg["slot"],
                          targetCardId=tg.get("card"))
        elif t in ("evolve", "super_evolve", "activate"):
            la.update(moveKind={"evolve": "Evolve", "super_evolve": "SuperEvolve", "activate": "Act"}[t],
                      index=d["board_slot"], cardId=d.get("card"))
        elif t == "use_extra_pp":
            la.update(moveKind="ExtraPp")
        else:
            continue
        out.append(la)
        ids.append(a)
    # AiRENA はエクストラPPを自動で払う。使えば出せるようになる手も legalActions に並べ、
    # 選ばれたら「エクストラPP → その手」の2手として進める
    extra = [a for a, d in zip(actions, descs) if d.get("type") == "use_extra_pp"]
    if extra:
        g2 = game.clone_game()
        g2.step(extra[0])
        seen = {json.dumps(d, sort_keys=True) for d in descs}
        more, more_ids, _ = legal_actions(g2, [a for a in g2.legal_actions()
                                               if json.dumps(json.loads(sc.describe_action(g2, a)), sort_keys=True) not in seen])
        for la, a in zip(more, more_ids):
            if la["moveKind"] in ("Play", "PlayEnhanced", "PlayAsAccelerate", "PlayAsAmulet", "Fuse"):
                out.append(la)
                ids.append((extra[0], a))
    return out, ids, "playing"


def arena_state(game, seat: int, actions: list[int]) -> tuple[dict, list[int]]:
    v = json.loads(sc.live_view(game, seat, 0))
    my_seat = 0 if v["first"] == 0 else 1
    me = to_player(v["me"], True, my_seat == 1, v["turn"], DECKS[seat])
    opp = to_player(v["opp"], False, my_seat == 0, v["turn"], DECKS[1 - seat])
    las, ids, phase = legal_actions(game, actions)
    first, second = (me, opp) if my_seat == 0 else (opp, me)
    state = {
        "gameId": "00000000-0000-0000-0000-000000000000", "status": "playing",
        "phase": ("mulligan_first" if my_seat == 0 else "mulligan_second") if phase == "mulligan" else "playing",
        "seq": len(HISTORY), "yourSeat": my_seat, "isYourTurn": True,
        "battle": {"first": first, "second": second, "current": my_seat, "totalTurns": v["turn"], "turnLimit": 80,
                   "winner": None, "isDraw": False, "isBothLose": False},
        "legalActions": las, "rulesVersion": 20, "actionHistory": list(HISTORY),
    }
    return state, ids


class ArenaProcessBot(h.ProcessBot):
    """主フェーズとマリガンは AiRENA 形式で、効果の選択は swb-core 形式で聞く stdio Bot。"""

    def __init__(self, command: str):
        super().__init__(command)
        self.name = "arena:" + command
        self.arena_moves = 0
        self.pending: list[int] = []  # Bot が手に付けた効果の選択（相対番号）

    def decide(self, game, seat: int, actions: list[int]) -> int:
        if getattr(self, "queue", None):
            a = self.queue.pop(0)
            if a in actions:
                return actions.index(a)
            self.queue = []
        first = json.loads(sc.describe_action(game, actions[0]))
        is_mulligan = first.get("type") == "choose" and str(first["option"].get("option_id", "")).startswith("mulligan:")
        if first.get("type") == "choose" and not is_mulligan:
            if self.pending:
                rel = self.pending.pop(0)
                targets = [k for k, a in enumerate(actions) if not is_control(json.loads(sc.describe_action(game, a)))]
                if 0 <= rel < len(targets):
                    return targets[rel]
            self.pending = []
            return super().decide(game, seat, actions)
        self.pending = []
        t0 = time.perf_counter()
        state, ids = arena_state(game, seat, actions)
        self.proc.stdin.write(json.dumps({"type": "decide_arena", "state": state}, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"{self.name} が応答しませんでした")
        r = json.loads(line)
        self.pending = list(r.get("choices") or [])
        self.latency.append(time.perf_counter() - t0)
        self.arena_moves += 1
        if is_mulligan:
            mask = sum(1 << i for i in r.get("return_indices", []))
            for k, a in enumerate(actions):
                if int(json.loads(sc.describe_action(game, a))["option_index"]) == mask:
                    return k
            return 0
        pick = ids[int(r["index"])]
        if isinstance(pick, tuple):
            self.queue = [pick[1]]
            return actions.index(pick[0])
        return actions.index(pick)


def play(bots: list, seed: int, max_steps: int, decks=None) -> dict:
    """harness.play と同じだが、AiRENA の actionHistory 相当を記録する。"""
    ids = h.deck_ids()
    decks = decks or [(ids, h.NEMESIS_CLASS), (ids, h.NEMESIS_CLASS)]
    g = sc.Game(decks[0][0], decks[0][1], decks[1][0], decks[1][1], seed)
    g.reset(seed)
    HISTORY.clear()
    DECKS[0], DECKS[1] = list(decks[0][0]), list(decks[1][0])
    steps = 0
    while steps < max_steps:
        acts = g.legal_actions()
        seat = g.decision_player
        k = bots[seat].decide(g, seat, acts)
        record(g, seat, acts[k])
        _, term, trunc = g.step(acts[k])
        steps += 1
        if term or trunc:
            return {"winner": g.winner, "turns": g.turn, "steps": steps, "truncated": bool(trunc)}
    return {"winner": None, "turns": g.turn, "steps": steps, "truncated": True}


def record(game, seat: int, action: int) -> None:
    d = json.loads(sc.describe_action(game, action))
    t = d.get("type")
    kind, card, target = None, None, None
    if t == "play":
        kind, card = "Play", d.get("card")
    elif t == "play_special":
        kind, card = PLAY_KINDS.get(d.get("mode_type"), "Play"), d.get("card")
    elif t == "begin_fusion":
        kind, card = "Fuse", d.get("card")
    elif t == "attack":
        kind, card = ("AttackLeader" if d["target"].get("zone") == "leader" else "Attack"), d.get("attacker")
        target = d["target"].get("card")
    elif t in ("evolve", "super_evolve", "activate"):
        kind, card = {"evolve": "Evolve", "super_evolve": "SuperEvolve", "activate": "Act"}[t], d.get("card")
    elif t == "use_extra_pp":
        kind = "ExtraPp"
    elif t != "end_turn":
        return
    v = json.loads(sc.live_view(game, seat, 0))
    HISTORY.append({
        "seq": len(HISTORY), "totalTurns": max(0, v["turn"] - 1), "playerTurnCount": v["me"]["turns_started"],
        "seat": 0 if v["first"] == 0 else 1, "actionType": "end_turn" if t == "end_turn" else "move", "moveKind": kind,
        "card": ref(card) if card else None, "targetCard": ref(target) if target else None, "description": t,
    })


_orig_make_bot = h.make_bot


def make_bot(spec: str, seed: int):
    if spec.startswith("arena:"):
        return ArenaProcessBot(spec[len("arena:"):])
    return _orig_make_bot(spec, seed)


if __name__ == "__main__":
    h.make_bot = make_bot
    h.play = play
    h.ProcessBot  # noqa: B018
    h.main()
