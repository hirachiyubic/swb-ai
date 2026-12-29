"""全デッキのモデルと練習相手を、順番に鍛え続ける。1 段階 = 学習 → 勝率の測定 → 良くなっていれば練習相手を入れ替え → 次のデッキ。

    python3 /mnt/project-files/cpu_league/code/league.py --worker N    作業役（番号は重ねない）
    python3 /mnt/project-files/cpu_league/code/league.py --merge       まとめ役（1 台だけ）

9.5 分ほどで戻る。「すべて終わりました」が出るまで、同じコマンドをくり返す。
plan.json   人が決めること（順番・周回数・1 段階の場面数）。途中で変えると、次の段階から効く。stop というファイルを置くと、いまの段階の終わりで止まる
state.json  いまの様子と結果（まとめ役だけが書く。進捗画面はこれを読む）
"""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--worker", type=int)
g.add_argument("--merge", action="store_true")
ap.add_argument("--top", type=Path, default=Path("/mnt/project-files/cpu_league"))
ap.add_argument("--wait", type=float, default=9.5)
x = ap.parse_args()
t_end, CODE, LOCAL = time.time() + 60 * x.wait, x.top / "code", Path.home() / "cpu_league" / "code"
say = lambda *a: print(*a, flush=True)  # noqa: E731
AGAIN = "まだ続きます。同じコマンドをもう一度実行してください。"


def read(f, d=None):
    try:
        return json.loads(Path(f).read_text())
    except (OSError, ValueError):
        return d


def again(secs=0):
    time.sleep(max(0, min(secs, t_end - time.time())))
    if time.time() >= t_end:
        say(AGAIN)
        raise SystemExit(0)


def save(s):
    s["time"] = time.time()
    (x.top / "state.json").write_text(json.dumps(s, ensure_ascii=False, indent=1))


def run(root):
    """学習を見守る。→ 終わったか"""
    left = max(0.2, (t_end - time.time()) / 60)
    p = subprocess.run([sys.executable, str(CODE / "run.py"), *(["--merge"] if x.merge else ["--worker", str(x.worker)]), "--root", str(root), "--code", str(CODE), "--wait", f"{left:.2f}"], text=True, stdout=subprocess.PIPE)
    out = p.stdout.strip().splitlines()
    say("\n".join(l[:200] for l in out if not l.startswith(("終わりました", "まだ続きます")))[-600:])
    if p.returncode:
        raise SystemExit(p.returncode)
    return any(l.startswith("終わりました") for l in out)


def prepare():
    subprocess.run([sys.executable, str(CODE / "run.py"), "--merge", "--root", "/nonexistent", "--code", str(CODE), "--wait", "0", "--prepare"], check=True)


def py(name, *a):
    subprocess.run([sys.executable, "-B", str(LOCAL / name), *map(str, a)], check=True)


def league_of(s, me=None, st=None):
    """練習相手の一覧。w は当たりやすさ（前回の勝率が低い相手ほど大きい。st の mult で増やせる）。
    特定の相手だけを狙うメンバー（for つき）は、はっきり強くなっていれば、その相手の練習にだけ入る。"""
    by, st = (s["members"].get(me) or {}).get("by") or {}, st or {}
    M = {k: m for k, m in s["members"].items() if m.get("cards")}
    if st.get("league"):
        names = st["league"]
    else:
        names = [k for k, m in M.items() if m.get("for") and me in m["for"] and m.get("strong")] + [k for k, m in M.items() if not m.get("for")]
    return [{"name": k, "class_id": M[k]["class_id"], "cards": M[k]["cards"], "file": M[k]["file"], "w": round(max(0.15, 1 - by.get(k, 0.5)) ** 2 * st.get("mult", {}).get(k, 1), 4)} for k in names]


# ---------------------------------------------------------------- 作業役
def worker():
    while True:
        again()
        s = read(x.top / "state.json")
        if not s or not s.get("run"):
            if s and s["phase"] == "done":
                return say("すべて終わりました。もう何もしなくて大丈夫です。")
            again(5); continue
        root = Path(s["run"])
        if s["phase"] == "train" and any((root / "global").glob("g*.bin")):
            say("いまの段階:", s["cycle"], "周目", s["deck"])
            if not run(root):
                return say(AGAIN)
            again(8)
        elif s["phase"] == "measure" and (root / "measure" / "job.json").exists() and not (root / "measure" / f"w{x.worker:02d}.json").exists():
            prepare()
            py("shard.py", "--job", root / "measure" / "job.json", "--worker", x.worker)
        else:
            again(5)


# ---------------------------------------------------------------- まとめ役
def start(s, plan, deck):
    st = plan.get("stages", {}).get(deck, {})
    mk, n = st.get("member", deck), s["cycle"]
    if st.get("from") and mk not in s["members"]:  # 別のメンバーの最新版から、新しいメンバーを作る
        o = s["members"][st["from"]]
        s["members"][mk] = {**{k: o[k] for k in ("cls", "class_id", "focus", "file", "critic")}, "cards": sorted(o["cards"], reverse=True), "title": st["title"], "for": st["for"], "ver": 0, "v4": o.get("v4")}
    m = s["members"][mk]
    root = x.top / "runs" / f"c{n:02d}_{deck}"
    if not any((root / "global").glob("g*.bin")):
        shutil.rmtree(root, ignore_errors=True)
        sets = {"focus": m.get("focus"), "foes": plan["foes"] + [s["members"][k]["file"] for k in ("generic",) if k in s["members"] and k != mk], "league": league_of(s, mk, st), "ver": 3, **plan["set"], **st.get("set", {})}
        py("init_run.py", "--root", root, "--start", m["file"], "--critic", m["critic"], "--set", *[f"{k}={json.dumps(v)}" for k, v in sets.items()])
    s.update(order=plan["order"], cycles=plan["cycles"], deck=deck, member=mk, stages={k: v["title"] for k, v in plan.get("stages", {}).items()}, phase="train", run=str(root), goal=read(root / "config.json")["goal_samples"], since=time.time())
    save(s)


def result(files):
    """各台の数を足して、勝率にする。"""
    out = {}
    for k in ("old", "new"):
        o = {}
        for r in ("v4", "league"):
            f, b = ([sum(d[k][r][i][j] for d in files) for j in (0, 1)] for i in (0, 1))
            o[r] = {"win": round((f[0] + b[0]) / (f[1] + b[1]), 4), "first": round(f[0] / f[1], 4), "second": round(b[0] / b[1], 4), "games": f[1] + b[1]}
        names = {n for d in files for n in d[k]["by"]}
        o["by"] = {n: round(sum(d[k]["by"].get(n, [0, 0])[0] for d in files) / max(1, sum(d[k]["by"].get(n, [0, 0])[1] for d in files)), 4) for n in sorted(names)}
        ex = {n: [d[k]["extra"][n] for d in files if n in d[k].get("extra", {})] for n in {n for d in files for n in d[k].get("extra", {})}}
        o["extra"] = {n: {"win": round(sum(a for a, _ in v) / sum(b for _, b in v), 4), "games": sum(b for _, b in v)} for n, v in sorted(ex.items())}
        out[k] = o
    return out


def measure(s, plan):
    st, mk = plan.get("stages", {}).get(s["deck"], {}), s.get("member") or s["deck"]
    root, m = Path(s["run"]), s["members"][mk if mk in s["members"] else s["deck"]]
    new = max((root / "steps").glob("step_*M.pt"))
    job = root / "measure" / "job.json"
    if not job.exists():
        job.parent.mkdir(exist_ok=True)
        job.write_text(json.dumps({"focus": m.get("focus"), "league": league_of(s, mk, st), "models": {"old": m["file"], "new": str(new)}, "games": plan["games"], "extra": {k: -(-v // plan["workers"]) for k, v in st.get("extra", {}).items()}}))
    s.update(phase="measure", since=s["since"] if s["phase"] == "measure" else time.time())
    save(s)
    while True:
        files = [d for f in job.parent.glob("w*.json") if (d := read(f))]
        late = time.time() - s["since"]
        if len(files) >= plan["workers"] or (files and late > 420) and len(files) >= plan["workers"] // 2 or files and late > 900:
            break
        again(3)
    r = result(files)
    gain = round((r["new"]["v4"]["win"] - r["old"]["v4"]["win"] + r["new"]["league"]["win"] - r["old"]["league"]["win"]) / 2, 4)
    if st.get("gate") == "league":  # 特定の相手だけを狙う段階は、その相手への勝率だけで決める
        gain = round(r["new"]["league"]["win"] - r["old"]["league"]["win"], 4)
        m["strong"] = gain >= st.get("strong", 0.02)
    ok = gain > 0
    if ok:
        cr = x.top / "models" / f"{s['deck']}_c{s['cycle']:02d}.critic.pt"
        py("finish.py", "--root", root, "--out", cr)
        keep = x.top / "models" / f"{s['deck']}_c{s['cycle']:02d}.pt"
        shutil.copyfile(new, keep)
        m.update(file=str(keep), critic=str(cr), ver=m.get("ver", 0) + 1)
    b = r["new" if ok else "old"]
    m.update(v4=b["v4"], league=b["league"], by=b["by"], measured=time.time())
    s["history"].append({"cycle": s["cycle"], "deck": s["deck"], "old": r["old"], "new": r["new"], "gain": gain, "adopted": ok, "league_frac": (read(root / "config.json") or {}).get("league_frac"), "mirror_cap": (read(root / "config.json") or {}).get("mirror_cap", 1.0), "sec": round(time.time() - (read(root / "config.json") and (root / "config.json").stat().st_mtime)), "time": time.time(), "run": str(root)})
    (root / "DONE").write_text(time.strftime("%F %T"))
    s.update(phase="next")
    save(s)
    say("測定:", s["deck"], "v4に", r["old"]["v4"]["win"], "→", r["new"]["v4"]["win"], "練習相手に", r["old"]["league"]["win"], "→", r["new"]["league"]["win"], "採用" if ok else "見送り")


def merge():
    prepare()
    while True:
        again()
        plan, s = read(x.top / "plan.json"), read(x.top / "state.json")
        if not plan or not s:
            again(5); continue
        if s["phase"] == "train":
            if not run(Path(s["run"])):
                return say(AGAIN)
            measure(s, plan)
        elif s["phase"] == "measure":
            measure(s, plan)
        elif s["phase"] == "done":
            return say("すべて終わりました。もう何もしなくて大丈夫です。")
        else:  # wait（始まる前）か next
            if (w := plan.get("after")) and not Path(w).exists():
                again(10); continue
            for k, r in list(plan.get("refresh", {}).items()):  # 始まる直前に、別の列で学習し終えたモデルへ差し替える
                m, r = s["members"][k], Path(r)
                if m.get("ver", 0) == 0 and not m.get("fresh"):
                    f, c = x.top / "models" / f"{k}_c00b.pt", x.top / "models" / f"{k}_c00b.critic.pt"
                    shutil.copyfile(max((r / "steps").glob("step_*M.pt")), f)
                    py("finish.py", "--root", r, "--out", c)
                    m.update(file=str(f), critic=str(c), fresh=True)
                    save(s)
            did = {h["deck"] for h in s["history"] if h["cycle"] == s["cycle"]}
            def todo():
                """この周でまだの段階。once は1周目だけ。if のメンバーがはっきり強くならなかったら飛ばす"""
                G = plan.get("stages", {})
                return [d for d in plan["order"] if d not in did and not (s["cycle"] > 1 and G.get(d, {}).get("once"))
                        and not ((c := G.get(d, {}).get("if")) and s["members"].get(c, {}).get("strong") is False)]
            rest = todo()
            if not rest:
                s["cycle"] += 1
                did = set()
                rest = todo()
            if s["cycle"] > plan["cycles"] or (x.top / "stop").exists():
                s.update(phase="done", run=None, deck=None)
                save(s); continue
            start(s, plan, rest[0])


merge() if x.merge else worker()
