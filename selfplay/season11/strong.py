"""対局の state（review.py が保存したもの）から、レートの高い相手の動きを集めて、自分の Bot と並べる。

    python -B selfplay/season11/strong.py 保存先 --log ログ... [--min 1600] [--name 相手名] [--mine]

相手ごとの勝敗とデッキ、マリガンの枚数、ターンごとに使ったカードと進化先、顔を殴った割合を出す。--mine で自分側を同じ形で出す。
"""
import argparse
import collections
import json
import re
from pathlib import Path

NAMES = {int(k): v for k, v in json.loads((Path(__file__).resolve().parents[2] / "stage10/card_names.json").read_text(encoding="utf-8")).items()}


def games(folder, logs):
    for log in logs:
        text = Path(log).read_text(encoding="utf-8")
        for m in re.finditer(r"game=(\S+) seat=(\d) 相手=(.*)\((\d+)\) rated", text):
            f = Path(folder) / f"{m[1]}.json"
            if f.exists():
                yield m[1], int(m[2]), m[3], int(m[4]), json.loads(f.read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--log", nargs="+", required=True)
    ap.add_argument("--min", type=int, default=1600)
    ap.add_argument("--name")
    ap.add_argument("--mine", action="store_true")
    x = ap.parse_args()
    group = collections.defaultdict(list)
    for gid, seat, name, rating, s in games(x.folder, x.log):
        if x.name and name != x.name or rating < x.min:
            continue
        side = seat if x.mine else 1 - seat
        group["自分" if x.mine else name].append((gid, side, rating, s))
    for name, rows in sorted(group.items(), key=lambda t: -max(r[2] for r in t[1])):
        plays, evolves = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
        spent, face, trade, won, mull = collections.Counter(), 0, 0, 0, []
        for _, side, _, s in rows:
            won += s["battle"]["winner"] == side
            for e in s["actionHistory"]:
                if e["seat"] != side:
                    continue
                t, k = e["playerTurnCount"], e.get("moveKind")
                c = NAMES.get((e.get("card") or {}).get("cardId"), "?")
                if e["actionType"] == "mulligan":
                    mull += [int(n) for n in re.findall(r"（(\d)枚", e["description"])] or [0]
                elif k and k.startswith("Play"):
                    plays[t][c + {"PlayEnhanced": "(強化)", "PlayAsAmulet": "(結晶)", "PlayAsAccelerate": "(加速)"}.get(k, "")] += 1
                    spent[t] += "エクストラPP" in e["description"]
                elif k in ("Evolve", "SuperEvolve"):
                    evolves[t][c + ("(超)" if k == "SuperEvolve" else "")] += 1
                face += k == "AttackLeader"
                trade += k == "Attack" or k == "AttackFollower"
        last = max(rows, key=lambda r: r[2])
        print(f"\n■ {name} 最高{last[2]} {len(rows)}局 {won}勝 マリガン平均{sum(mull) / max(len(mull), 1):.1f}枚 顔を殴った割合 {face / max(face + trade, 1):.0%} エクストラPP {dict(spent + collections.Counter())}")
        p = last[3]["battle"]["first" if last[1] == 0 else "second"]
        print("  デッキ:", ", ".join(f"{NAMES.get(c, c)}x{n}" for c, n in sorted(collections.Counter(d["cardId"] for d in p["initialDeck"]).items())))
        for t in sorted(set(plays) | set(evolves)):
            print(f"  {t}T 使用 {', '.join(f'{c}{n}' for c, n in plays[t].most_common(8))}  進化 {', '.join(f'{c}{n}' for c, n in evolves[t].most_common(5))}")


if __name__ == "__main__":
    main()
