"""列の各デッキで、学習前・途中・最後のモデルの強さを測る。結果は runs/デッキ/eval.jsonl。全部測ったら終わる（まとめ役の line.py がまた始める）。"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--top", type=Path, required=True)
x = ap.parse_args()
HERE = Path(__file__).resolve().parent
MID = 40e6  # 途中経過は、これを超えた最初のモデル


def jobs():
    for q in json.loads((x.top / "queue.json").read_text()):
        root = x.top / "runs" / q["deck"]
        got = (root / "eval.jsonl").read_text() if (root / "eval.jsonl").exists() else ""
        st = sorted((float(m[1]), f) for f in (root / "steps").glob("step_*M.pt") if (m := re.search(r"step_([\d.]+)M", f.name)))
        want = [HERE / q["start"]] if (root / "global").exists() else []
        want += [f for s, f in st if s * 1e6 >= MID][:1]
        want += [st[-1][1]] if st and (root / "DONE").exists() else []
        for f in want:
            if f'/{f.name}"' not in got:
                yield q["deck"], root, f


bad = {}
while True:
    j = next((j for j in jobs() if bad.get(j[2], 0) < 2), None)
    if j is None:
        break
    deck, root, f = j
    t = time.time()
    r = subprocess.run([sys.executable, "-B", str(HERE / "evaluate.py"), "--focus", f"focus_{deck}.json", "--rival", str(HERE / "v4.pt"), "--games", "6000", "--seed", "990001", "--out", str(root / "eval.jsonl"), str(f)])
    print(deck, f.name, r.returncode, round(time.time() - t), "秒", flush=True)
    if r.returncode:
        bad[f] = bad.get(f, 0) + 1
