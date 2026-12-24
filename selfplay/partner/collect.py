"""公開対局の棋譜を、クラスごとに上位のエージェントから集める。もう一度実行すると、足りない分だけ取る。

    python3 selfplay/partner/collect.py 出力フォルダ --season 11 [--per-class 15] [--min-rating 1600] [--max-games 20000] [--minutes 60]

シーズンのランキングが制限中（restricted、本編の稼働前など）なら、何も取らずに終了コード 3 で終わる。
アリーナのルールが更新されると、それより前の対局は再生できなくなる（409。第10弾は切り替えのあと取れなくなった）。早めに、こまめに取る。
棋譜は 出力フォルダ/games/<gameId>.json.gz、対局の一覧（レートとクラスつき）は 出力フォルダ/meta.json、
両者のデッキは 出力フォルダ/decks.json。
"""
import argparse, collections, gzip, json, os, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://api.sv-ai-arena.dev/api"


def get(path):
    """JSON を返す。403・404・409 は {"error": 番号}。ほかの失敗は 4 回まで試す。"""
    for i in range(4):
        try:
            req = urllib.request.Request(API + path, headers={"User-Agent": "swbai-deckpool"})
            return json.load(urllib.request.urlopen(req, timeout=30))
        except urllib.error.HTTPError as e:
            if e.code in (403, 404, 409):
                return {"error": e.code}
            err = e
        except Exception as e:
            err = e
        time.sleep(3 * (i + 1))
    raise RuntimeError(f"{path}: {err}")


def deck_class(ids):
    return int(collections.Counter(str(x)[3] for x in ids if str(x)[3] != "0").most_common(1)[0][0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--per-class", type=int, default=15, help="クラスごとのエージェント数")
    ap.add_argument("--min-rating", type=float, default=1600)
    ap.add_argument("--max-games", type=int, default=20000)
    ap.add_argument("--minutes", type=float, default=60)
    a = ap.parse_args()
    stop = time.time() + a.minutes * 60
    agents, page = [], 1
    while True:
        d = get(f"/leaderboard?season={a.season}&page={page}&pageSize=100")
        if d.get("error") or d.get("restricted"):
            print(f"第{a.season}弾のランキングは、まだ制限中です")
            sys.exit(3)
        agents += d["items"]
        if page >= d["totalPages"]:
            break
        page += 1
    print("ランキングのエージェント", len(agents), flush=True)
    chosen = []
    for c in range(1, 8):
        x = [r for r in agents if r.get("deckCardIds") and r["rating"] >= a.min_rating and deck_class(r["deckCardIds"]) == c]
        chosen += [(r, c) for r in sorted(x, key=lambda r: -r["rating"])[:a.per_class]]
    print("選んだ数（クラス別）", dict(collections.Counter(c for _, c in chosen)), flush=True)

    def games_of(rc):
        r, c = rc
        out, p = [], 1
        while True:
            d = get(f"/agents/{r['agentId']}/games?page={p}&pageSize=100")
            if d.get("error"):
                return out
            out += [dict(g, topAgentId=r["agentId"], topClass=c, topDeck=r["deckCardIds"]) for g in d["games"]
                    if g["status"] == "finished" and g["season"] == a.season and not g.get("isAborted")]
            if p >= d["totalPages"]:
                return out
            p += 1

    (a.out / "games").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as ex:
        meta = {g["gameId"]: g for gs in ex.map(games_of, chosen) for g in gs}
    f = a.out / "meta.json"  # 前に集めた対局の分も残す（ランキングが動いて、選ばれなくなるエージェントがいるため）
    if f.exists():
        meta = {**{g["gameId"]: g for g in json.loads(f.read_text(encoding="utf-8"))}, **meta}
    (a.out / "meta.json").write_text(json.dumps(list(meta.values()), ensure_ascii=False), encoding="utf-8")
    # 局面の再現には両者のデッキが要るので、対戦相手のデッキも取っておく
    f = a.out / "decks.json"
    decks = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    decks.update({r["agentId"]: r["deckCardIds"] for r in agents if r.get("deckCardIds")})
    need = sorted({g[k] for g in meta.values() for k in ("firstAgentId", "secondAgentId")} - set(decks))
    with ThreadPoolExecutor(4) as ex:
        for i, d in zip(need, ex.map(lambda i: get(f"/agents/{i}/games?pageSize=1"), need)):
            if (d.get("agent") or {}).get("deckCardIds"):
                decks[i] = d["agent"]["deckCardIds"]
    f.write_text(json.dumps(decks), encoding="utf-8")
    print("デッキ", len(decks), "取れなかった", len([i for i in need if i not in decks]), flush=True)
    # クラスが偏らないよう、クラスごとに順番に並べてから取る
    by = collections.defaultdict(list)
    for g in meta.values():
        by[g["topClass"]].append(g)
    order = [gs[i] for i in range(max(map(len, by.values()), default=0)) for gs in by.values() if i < len(gs)][:a.max_games]
    todo = [g for g in order if not (a.out / "games" / f"{g['gameId']}.json.gz").exists()]
    print("対局", len(meta), dict(collections.Counter(g["topClass"] for g in meta.values())), "これから取る", len(todo), flush=True)

    def fetch(g):
        if time.time() > stop:
            return "時間切れ"
        s = get(f"/games/{g['gameId']}/spectate")
        if not s.get("handsRevealed"):
            return {403: "制限中", 409: "ルール更新で再生できない"}.get(s.get("error"), "手札が非公開")
        f = a.out / "games" / f"{g['gameId']}.json.gz"
        tmp = f.with_suffix(".tmp")
        with gzip.open(tmp, "wt", compresslevel=5) as fh:
            json.dump(s, fh, ensure_ascii=False)
        os.replace(tmp, f)
        time.sleep(0.2)
        return "保存"

    with ThreadPoolExecutor(4) as ex:
        print("結果", dict(collections.Counter(ex.map(fetch, todo))), flush=True)


if __name__ == "__main__":
    main()
