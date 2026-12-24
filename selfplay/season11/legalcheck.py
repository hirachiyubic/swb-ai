"""実戦で残した state について、AiRENA が許した手と、エンジンが見ている手を突き合わせる。どちらかにしかない手を札ごとに数える。

    python -B selfplay/season11/legalcheck.py BOTフォルダ states/*.jsonl

「ボットに見えない手」が残っていると、倒し切れる場面でターンを終えるような見落としになる（12/24 のベルテゾールの件）。
"""
import ctypes as C
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "selfplay")]
import search_duel as D  # noqa: E402

NAMES = json.loads((ROOT / "stage10/card_names.json").read_text(encoding="utf-8"))
SERVER = {"Play": "札", "PlayEnhanced": "札", "PlayAsAmulet": "札", "Attack": "攻撃", "AttackLeader": "顔", "Act": "アクト", "Evolve": "進化", "SuperEvolve": "超進化", "Fuse": "融合"}
ENGINE = {"play": "札", "play_special": "札", "attack": "攻撃", "activate": "アクト", "evolve": "進化", "super_evolve": "超進化", "fuse": "融合", "fusion": "融合"}


def server_moves(state):
    out = {}
    for a in state["legalActions"]:
        kind = SERVER.get(a.get("moveKind"))
        if kind:
            out[(kind, a["index"], a.get("target") if kind == "攻撃" else None)] = a.get("cardId")
        elif a["actionType"] == "move":
            out[(a["moveKind"], a.get("index"), None)] = a.get("cardId")
    return out


def engine_moves(lib, spec):
    env = lib.swb_env_open(spec.encode())
    if not env:
        return None
    p = lib.swb_env_eval(env, None, None)
    out = {}
    for a in json.loads(C.string_at(p)):
        d = a["desc"]
        kind = ENGINE.get(d["type"])
        if not kind:
            if d["type"] != "end_turn":
                out[(d["type"], None, None)] = d.get("card")  # use_extra_pp など
            continue
        slot = next((d[k] for k in ("hand_slot", "attacker_slot", "board_slot") if k in d), None)
        target = None
        if kind == "攻撃":
            t = d["target"]
            kind, target = ("攻撃", t["slot"]) if t.get("zone") == "board" else ("顔", None)
        out[(kind, slot, target)] = d.get("card", d.get("attacker"))
    lib.swb_free_string(p)
    lib.swb_env_free(env)
    return out


def main():
    bot, files = sys.argv[1], sys.argv[2:]
    lib = D.load_lib(None)
    lib.swb_env_open.restype, lib.swb_env_open.argtypes = C.c_void_p, [C.c_char_p]
    lib.swb_env_eval.restype, lib.swb_env_eval.argtypes = C.c_void_p, [C.c_void_p] * 3
    proc = subprocess.Popen(["dotnet", "swbai.dll", "stdio", "--bot", "rule"], cwd=bot, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    total, broken, count, where = 0, 0, Counter(), defaultdict(list)
    for f in files:
        for line in open(f, encoding="utf-8"):
            s = json.loads(line)
            if not s["isYourTurn"] or not s["legalActions"] or s["legalActions"][0]["actionType"] == "mulligan":
                continue
            proc.stdin.write(json.dumps({"type": "build_spec", "state": s}) + "\n")
            proc.stdin.flush()
            engine = engine_moves(lib, proc.stdout.readline())
            total += 1
            if engine is None:
                broken += 1
                continue
            server = server_moves(s)
            if engine.pop(("use_extra_pp", None, None), 0) is None:  # エクストラPP が要る手は、エンジンでは起動してから出る
                server = {k: v for k, v in server.items() if k in engine or k[0] not in ("札", "アクト")}
            for label, a, b in (("ボットに見えない手", server, engine), ("実際には出せない手", engine, server)):
                # 同じ札が2枚あると AiRENA は片方だけを出す。手札の札は番号でなく札で比べる
                seen = {(k[0], b[k]) for k in b if k[0] == "札"}
                for key in {(k[0], a[k]) for k in a.keys() - b.keys()} - seen:
                    count[(label, *key)] += 1
                    where[(label, *key)].append(f"{Path(f).stem[:8]}:{s['seq']}")
    proc.stdin.close()
    print(f"{total}局面（組み立てられない {broken}）")
    for (label, kind, card), n in count.most_common():
        print(f"{label} {kind} {NAMES.get(str(card), card)} {n}回  例 {' '.join(where[(label, kind, card)][:3])}")


if __name__ == "__main__":
    main()
