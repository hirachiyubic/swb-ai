"""いくつものデッキを、列（queue.json）の順に 1 つずつ学習する。準備・開始・再開・次のデッキへの移動を 1 コマンドで。9.5 分ほどで戻る。

    python3 /mnt/project-files/cpu_token_classes/code/line.py --worker N    作業役（番号は重ねない）
    python3 /mnt/project-files/cpu_token_classes/code/line.py --merge       まとめ役（1 台だけ。強さの測定も受け持つ）

「すべて終わりました」が出るまで、同じコマンドをくり返す。queue.json は途中で足したり並べ替えたりしてよい（終わったデッキは飛ばす）。
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--worker", type=int)
g.add_argument("--merge", action="store_true")
ap.add_argument("--top", type=Path, default=Path("/mnt/project-files/cpu_token_classes"))
ap.add_argument("--wait", type=float, default=9.5)
x = ap.parse_args()
t_end = time.time() + 60 * x.wait
CODE = x.top / "code"
say = lambda *a: print(*a, flush=True)  # noqa: E731


def queue():
    while True:
        try:
            return json.loads((x.top / "queue.json").read_text())
        except (OSError, ValueError):  # まだ置かれていないか、書き途中
            if time.time() > t_end:
                say("まだ続きます。同じコマンドをもう一度実行してください。")
                raise SystemExit(0)
            time.sleep(5)


def run(root):
    left = (t_end - time.time()) / 60
    p = subprocess.run([sys.executable, str(CODE / "run.py"), *(["--merge"] if x.merge else ["--worker", str(x.worker)]), "--root", str(root), "--code", str(CODE), "--wait", f"{max(0.3, left):.2f}"], text=True, stdout=subprocess.PIPE)
    out = p.stdout.strip().splitlines()
    say("\n".join([l for l in out if not l.startswith(("終わりました", "まだ続きます"))][-2:] if p.returncode == 0 else out[-30:]))
    if p.returncode:
        raise SystemExit(p.returncode)
    return any(l.startswith("終わりました") for l in out)


def init(q, root):
    """まとめ役が、まだ始まっていないデッキの設定とはじめのモデルを作る。"""
    if (root / "global").exists() and any((root / "global").glob("g*.bin")):
        return
    shutil.rmtree(root, ignore_errors=True)  # モデルがまだないので、途中で切れた準備の残りだけ
    subprocess.run([sys.executable, str(CODE / "run.py"), "--merge", "--root", "/nonexistent", "--code", str(CODE), "--wait", "0", "--prepare"], check=True)
    local = Path.home() / "cpu_token" / "code"
    foes = ["nm6.pt", "v4.pt", "v3.pt", "fc50M.bin"]  # 先に終わったデッキのモデルも、練習相手に加える
    foes += [str(max((x.top / "runs" / d["deck"] / "steps").glob("step_*M.pt"))) for d in queue() if (x.top / "runs" / d["deck"] / "DONE").exists()]
    subprocess.run([sys.executable, "-B", str(local / "init_run.py"), "--root", str(root), "--start", str(local / q["start"]), "--critic", q.get("critic", "critic_nm6.pt"), "--set", f'focus="focus_{q["deck"]}.json"', f"foes={json.dumps(foes)}", *q.get("set", [])], check=True)


def measure():
    """強さの測定を裏で動かす（まとめ役の機械で。まとめる計算は軽い）。"""
    local = Path.home() / "cpu_token"
    if subprocess.run(["pgrep", "-f", "measure.py --top"], capture_output=True).returncode and (local / "code" / "measure.py").exists():
        with open(local / "measure.log", "a") as f:
            subprocess.Popen([sys.executable, "-u", "-B", str(local / "code" / "measure.py"), "--top", str(x.top)], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)


while True:
    rest = [q for q in queue() if not (x.top / "runs" / q["deck"] / "DONE").exists()]
    if not rest:
        if x.merge:
            measure()
            time.sleep(5)
        if x.merge and subprocess.run(["pgrep", "-f", "measure.py --top"], capture_output=True).returncode == 0:
            say("学習は終わり。強さの測定が残っています。同じコマンドをもう一度実行してください。")
            time.sleep(max(0, t_end - time.time()))
            break
        say("すべて終わりました。もう何もしなくて大丈夫です。")
        break
    q, root = rest[0], x.top / "runs" / rest[0]["deck"]
    if time.time() > t_end:
        say("まだ続きます。同じコマンドをもう一度実行してください。")
        break
    if x.merge:
        init(q, root)
        measure()
    elif not any((root / "global").glob("g*.bin")):
        time.sleep(5)
        continue
    say("いまのデッキ:", q["deck"])
    if not run(root):
        say("まだ続きます。同じコマンドをもう一度実行してください。")
        break
    if x.merge:
        (root / "DONE").write_text(time.strftime("%F %T"))
        measure()
    else:
        time.sleep(10)  # まとめ役が DONE を書くまで待つ
