"""1試合を日本語で書き出す。

使い方: python watch.py --bundle bundle11.json --a royal_snow --b dragon_ramp --seed 3
"""
import argparse
import json

import plans
import rulebot
from howto import NAMES

sc = rulebot.sc
KIND = {"play": "使う", "play_special": "使う", "attack": "攻撃", "evolve": "進化", "super_evolve": "超進化", "activate": "起動",
        "use_extra_pp": "エクストラPP", "choose": "選ぶ"}


def name(cid):
    return NAMES.get(cid, str(cid))


def board(rows):
    return "、".join(name(u["card"]) + (f" {u['atk']}/{u['hp']}" if "atk" in u else "") for u in rows) or "なし"


def turn_line(view, title):
    me, opp = view["me"], view["opp"]
    hand = "、".join(f"{name(c)}({i.get('cost')})" for c, i in zip(me["hand"], me["hand_info"]))
    return (f"\n■ {me['turns_started']}ターン目 {title}  体力 {me['hp']} 対 {opp['hp']}  PP {me['pp']}/{me['max_pp']}\n"
            f"  手札：{hand}\n  自分の場：{board(me['board'])}\n  相手の場：{board(opp['board'])}")


def action_line(d):
    target = d.get("target") or (d.get("option") or {}).get("target") or {}
    who = d.get("card") or d.get("attacker")
    text = KIND.get(d["type"], d["type"]) + (f"：{name(who)}" if who else "")
    if d["type"] == "play_special":
        text += f"（{d.get('mode', '')}）"
    if target:
        text += " → " + (name(target["card"]) if target.get("card") else "リーダー")
    elif d["type"] == "choose":
        text += "：" + str((d.get("option") or {}).get("option_id", ""))
    return "  " + text


def watch(bundle, a, b, seed=1, first=0):
    sc.load_bundle(str(bundle))
    book, decks = rulebot.CardBook(bundle), plans.load()
    pair = [decks[a], decks[b]]
    seen = [None]

    def show(game, seat, action):
        d = json.loads(sc.describe_action(game, action))
        if (game.turn, seat) != seen[0]:
            seen[0] = (game.turn, seat)
            print(turn_line(json.loads(sc.live_view(game, seat, 0)), pair[seat]["title"]))
        if d["type"] != "end_turn":
            print(action_line(d))

    bots = [rulebot.RuleBot(book, d["plan"]) for d in pair]
    winner, _ = rulebot.play_game(bots, [(d["cards"], d["class_id"]) for d in pair], seed, first, on_step=show)
    print("\n決着なし" if winner is None else f"\n勝ち：{pair[winner]['title']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", required=True)
    p.add_argument("--a", default="royal_snow")
    p.add_argument("--b", default="dragon_ramp")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--first", type=int, default=0, help="0 なら a が先攻")
    x = p.parse_args()
    watch(x.bundle, x.a, x.b, x.seed, x.first)
