"""Colab 版と Kaggle 版のノートブックで共通のセル（スマホ通知・ログ付き実行）。"""

# ノートブックの変数 RUN・RUN_DIR・T0・NTFY_TOPIC・NOTIFY_MINUTES・STATUS_FILE を使う
NOTIFY_CELL = r"""
スマホ通知（ntfy.sh）と状態ファイル（STATUS_FILE）。学習中は裏で NOTIFY_MINUTES ごとに途中経過を送る
import json, threading, time, urllib.request
from pathlib import Path
def hm(sec):
    sec = max(0, int(sec)); return f'{sec // 3600}時間{sec % 3600 // 60:02d}分'

def notify(title, message, tags=()):
    print(f'[通知] {title}｜{message}')
    if not NTFY_TOPIC:
        return
    body = json.dumps({'topic': NTFY_TOPIC, 'title': title, 'message': message, 'tags': list(tags)}).encode()
    try:
        urllib.request.urlopen(urllib.request.Request('https://ntfy.sh/', data=body, headers={'Content-Type': 'application/json'}), timeout=15)
    except Exception as e:
        print('通知を送れませんでした:', e)

def read_jsonl(path, last=None):
    try:
        lines = Path(path).read_text().splitlines()
    except FileNotFoundError:
        return []
    out = []
    for l in (lines[-last:] if last else lines):
        try:
            out.append(json.loads(l))
        except ValueError:
            pass
    return out

def status_text(train_start=None, deadline=None):
    hist = read_jsonl(Path(RUN_DIR) / 'history.jsonl', last=400)
    evals = read_jsonl(Path(RUN_DIR) / 'eval.jsonl', last=1)
    lines = [f'経過 {hm(time.time() - T0)}' + (f'・学習の残り {hm(deadline - time.time())}' if deadline else '')]
    if hist:
        h = hist[-1]
        recent = [r for r in hist if r['time'] >= h['time'] - 600] or hist[-1:]
        r0 = recent[0]
        speed = (h['games'] - r0['games']) / (h['time'] - r0['time']) if h['time'] > r0['time'] else float('nan')
        lines.append(f"更新 {h['update']:,} 回・通算 {h['games'] / 1e6:.2f}M 局・直近 {speed:,.0f} 局/秒")
        lines.append(f"エントロピー {h['ent']:.3f}・価値の説明率 {h['explained_var']:.2f}")
    if evals:
        e = evals[-1]
        vp = f"・{e['vs_past_name']} に {e['vs_past']['win_rate']:.0%}" if 'vs_past' in e else ''
        lines.append(f"定点評価（更新 {e['update']:,}）: BC に {e['vs_bc']['win_rate']:.1%}{vp}・ランダムに {e['vs_random']['win_rate']:.0%}")
    return '\n'.join(lines)

def write_status(state, text):
    Path(STATUS_FILE).write_text(f'{time.strftime("%Y-%m-%d %H:%M")} UTC｜{RUN}｜{state}\n{text}\n')

class Reporter:
    def __init__(self, deadline):
        self.deadline, self.stop = deadline, threading.Event()
        self.t = threading.Thread(target=self.loop, daemon=True)
    def loop(self):
        nxt = time.time() + NOTIFY_MINUTES * 60
        while not self.stop.wait(60):
            text = status_text(deadline=self.deadline)
            write_status('学習中', text)
            if time.time() >= nxt:
                notify(f'{RUN} 学習中', text, ['hourglass_flowing_sand'])
                nxt += NOTIFY_MINUTES * 60
    def __enter__(self):
        self.t.start(); return self
    def __exit__(self, *a):
        self.stop.set(); self.t.join(5)
"""

# 子プロセスの出力を表示しながらログに書く（Warning の行は捨てる）。終了コードを返す
RUN_LOGGED = r"""
import subprocess
def run_logged(cmd, log):
    print('$', ' '.join(cmd), flush=True)
    with open(log, 'a') as lf, subprocess.Popen(cmd, cwd=str(SRC), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as p:
        for line in p.stdout:
            if 'Warning' in line:
                continue
            print(line, end='', flush=True); lf.write(line); lf.flush()
    return p.returncode
"""
