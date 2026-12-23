"""ランクマのログ（run_lap.sh）を1周ごとに振り返る。

    SVA_USER_KEY=... python -B selfplay/season11/review.py ログ エージェント番号 [--states 保存先] [--moves 対局IDの頭]

勝敗・相手・先後、新カード（111 で始まる番号）の使用回数、swb-core の予測と実際が食い違った手、
探索の失敗を並べる。--moves で1局の両者の行動を1ターンずつ出す。
"""
import argparse
import collections
import json
import os
import re
import time
import urllib.request
from pathlib import Path

API = "https://api.sv-ai-arena.dev/api"
CLASS = "ニュートラル エルフ ロイヤル ウィッチ ドラゴン ナイトメア ビショップ ネメシス".split()
NAMES = {int(k): v for k, v in json.loads((Path(__file__).resolve().parents[2] / "stage10/card_names.json").read_text(encoding="utf-8")).items()}


def state(gid, agent, folder):
    f = folder / f"{gid}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    req = urllib.request.Request(f"{API}/games/{gid}/state", headers={"X-Api-Key": os.environ["SVA_USER_KEY"], "X-Agent-Index": str(agent)})
    for i in range(4):
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                s = json.load(r)
            break
        except OSError:
            time.sleep(2 ** i)
    else:
        raise SystemExit(f"{gid} の state を取れませんでした")
    f.write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    return s


def class_of(p):
    c = collections.Counter(x["cardId"] // 10000 % 10 for x in p["initialDeck"])
    c.pop(0, None)
    return CLASS[c.most_common(1)[0][0]] if c else "?"


def named(text):
    return re.sub(r"\b(\d{8})\b", lambda m: NAMES.get(int(m[1]), m[1]), text)


def show_moves(s):
    me, turn = s["yourSeat"], None
    for e in s["actionHistory"]:
        t = (e["seat"], e["playerTurnCount"])
        if t != turn:
            turn = t
            print(f"\n{'自分' if e['seat'] == me else '相手'} {e['playerTurnCount']}ターン目:", end=" ")
        print(e.get("description") or e["actionType"], end=" / ")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("agent", type=int)
    ap.add_argument("--states", type=Path, default=Path("/tmp/s11_states"))
    ap.add_argument("--moves")
    x = ap.parse_args()
    x.states.mkdir(parents=True, exist_ok=True)
    text = Path(x.log).read_text(encoding="utf-8")
    starts = {m[1]: (int(m[2]), m[3], int(m[4])) for m in re.finditer(r"game=(\S+) seat=(\d) 相手=(.*)\((\d+)\) rated", text)}
    ends = re.findall(r"\[\d+/\d+\] (\w+) vs .* turns=(\d+) game=(\S+)", text)
    used, wins = collections.Counter(), 0
    for outcome, turns, gid in ends:
        seat, opp, rating = starts.get(gid, (0, "?", 0))
        s = state(gid, x.agent, x.states)
        me, foe = (s["battle"][k] for k in (("first", "second") if seat == 0 else ("second", "first")))
        wins += outcome == "win"
        for e in s.get("actionHistory") or []:
            c = (e.get("card") or {}).get("cardId", 0)
            if e["seat"] == seat and c // 100000 == 111 and str(e.get("moveKind")).startswith("Play"):
                used[c] += 1
        print(f"{'○' if outcome == 'win' else '×'} {'先' if seat == 0 else '後'} {class_of(foe)} {opp}({rating}) {turns}T 体力{me['life']}-{foe['life']} {gid[:8]}")
        if x.moves and gid.startswith(x.moves):
            show_moves(s)
    print(f"{wins}勝{len(ends) - wins}敗")
    print("新カードの使用:", {NAMES.get(k, k): v for k, v in used.most_common()})
    wrong = collections.defaultdict(list)
    for move, want, got in re.findall(r"予測と違う: (.*)\n\s+予測 (.*)\n\s+実際 (.*)", text):
        wrong[move].append((want, got))
    print("予測と違った手:", named(str({k: len(v) for k, v in sorted(wrong.items(), key=lambda t: -len(t[1]))})))
    for move, rows in wrong.items():
        print(named(f"- {move}\n    予測 {rows[0][0]}\n    実際 {rows[0][1]}"))
    for word in ("探索に失敗", "対応しません", "対応なし", "拒否", "409", "知らないカード", "Unhandled"):
        hit = [l for l in text.splitlines() if word in l]
        if hit:
            print(f"{word}: {len(hit)}件  例 {hit[0][:300]}")


if __name__ == "__main__":
    main()
