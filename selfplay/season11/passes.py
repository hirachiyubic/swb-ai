"""PP を2以上残してターンを終えようとする局面を集め、終える手と札を出す手の評価値を並べる。

    python -B selfplay/season11/passes.py BOTフォルダ モデル states/*.jsonl [--param waste=0.05]
"""
import argparse
import ctypes as C
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "selfplay")]
NAMES = json.loads((ROOT / "stage10/card_names.json").read_text(encoding="utf-8"))


def start(model, params):
    global D, L, M, P
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    import search_duel as D
    L, M, P = D.load_lib(None), D.Model(model, 1), params
    L.swb_env_open.restype, L.swb_env_open.argtypes = C.c_void_p, [C.c_char_p]
    L.swb_env_eval.restype, L.swb_env_eval.argtypes = C.c_void_p, [C.c_void_p, C.c_void_p, C.c_void_p]
    L.swb_teacher_last_q.argtypes = [C.c_void_p, C.POINTER(C.c_int), C.POINTER(C.c_float), C.c_int]


def look(job):
    path, line = job
    s = json.loads(line)
    me, opp = s["me"], s["opp"]
    if me["pp"] < 2 or not me["turns_started"]:
        return None
    env = L.swb_env_open(line.encode())
    p = L.swb_env_eval(env, None, None)
    acts = {a["action"]: a["desc"] for a in json.loads(C.string_at(p))}
    L.swb_free_string(p)
    plays = {a: d for a, d in acts.items() if d["type"] in ("play", "play_special")}
    out = None
    if plays:
        bot = D.Bot(L, "16/64" + P, 1, M, 0.5, opp["class_id"], opp["deck_list"])
        a = bot.act(env)
        n = 128
        ids, q = (C.c_int * n)(), (C.c_float * n)()
        k = L.swb_teacher_last_q(bot.t, ids, q, n)
        qs = {ids[i]: q[i] for i in range(k)}
        bot.close()
        end = next((x for x, d in acts.items() if d["type"] == "end_turn"), None)
        best = max((x for x in qs if x in plays), key=qs.get, default=None)
        if end in qs and best is not None:
            card = NAMES.get(str(plays[best].get("card")), plays[best].get("card"))
            out = (acts[a]["type"], Path(path).stem[:8], me["turns_started"], me["pp"], me["hp"], opp["hp"], round(qs[end], 3), round(qs[best], 3), card)
    L.swb_env_free(env)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bot")
    ap.add_argument("model")
    ap.add_argument("states", nargs="+")
    ap.add_argument("--param", default="")
    x = ap.parse_args()
    jobs = []
    for f in x.states:
        r = subprocess.run(["dotnet", "swbai.dll", "specs", "--states", os.path.abspath(f)], cwd=x.bot, capture_output=True, text=True, check=True)
        jobs += [(f, line) for line in r.stdout.splitlines()]
    rows = []
    with ProcessPoolExecutor(3, initializer=start, initargs=(x.model, "," + x.param if x.param else "")) as pool:
        rows = [r for r in pool.map(look, jobs, chunksize=4) if r]
    ends = [r for r in rows if r[0] == "end_turn"]
    print(f"{len(jobs)}局面、出せる札があって PP2 以上が {len(rows)}、うち何も出さずに終える {len(ends)}")
    for r in ends:
        print(f"  {r[1]} {r[2]}T PP{r[3]} 体力{r[4]}-{r[5]} 終える {r[6]} 出す {r[7]}（{r[8]}）差 {r[6] - r[7]:.3f}")


if __name__ == "__main__":
    main()
