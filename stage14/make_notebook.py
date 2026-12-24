"""stage14_100m_colab.ipynb を作る（1億局の自己対戦。L4）。

    python -B stage14/make_notebook.py

スクリプト本体は埋め込むので、スクリプトを直したらこれを実行し直す。
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "stage3"))
from notebook_common import NOTIFY_CELL  # noqa: E402

NTFY_TOPIC = "swb-ppo-p2yfusaf62cz"  # 段階3〜9と同じ宛先
SCRIPTS = ["stage10/set11_engine.patch", "stage10/set11_cards.py", "stage10/rulebot.py", "stage10/plans.py", "stage2/train_bc.py", "stage6/plus.py",
           "stage12/card_net.py", "stage3/train_ppo.py", "stage11/make_decks.py", "stage11/export.py", "stage11/duel.py", "stage14/decks.py", "stage14/start.py"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


def embed(name):
    return code(f"%%writefile /content/s14/{Path(name).name}\n" + (ROOT / name).read_text(encoding="utf-8"))


cells = [
    md("""
# 段階14：1億局の自己対戦（L4・途中で切れても続きから）

**L4 GPU ランタイム**を選び、「ランタイム → すべてのセルを実行」を押すだけです。前に使った Drive なら、新しく置くファイルはありません。

- **時間の目安**：前に L4 で測った速さは毎秒 1,550〜2,400 局でした。1億局は 12〜18 時間ほどです。学習中の行の「100M 局まで」に、実際の残り時間が出ます。
- **切れたとき**：もう一度「すべてのセルを実行」を押せば続きから進みます。戻るのは長くて30分ほどです。何日かに分けても大丈夫です。
- **1,000万局ごと**に、始めのモデル・1つ前のモデルと戦わせて表に足し、使える形（.onnx）を Drive の `swb/results/` に残します。途中でやめても、そこまでのモデルを使えます。
- **伸びが止まったら**、ユニットを無駄にしないよう自動で止まります（4,000万局より後で、3回続けて伸びないとき）。最後まで回すなら `STOP_IF_FLAT = False` にしてください。

段階12・13と違うところ

1. 新しい手を試す強さを、1億局かけてゆっくり下げます（これまでは約900万局で下げきっていました）。
2. 相手も自分も、ランキングで使われている第11弾のデッキが中心です。
3. 過去の自分のうち、苦手な相手と多く戦います。ルールBotとの対局は遅いので外しました。

**見どころ**：表の「始めのモデルに」が上がり続けていれば伸びています。「知らないデッキ」は、学習に入れていないデッキどうしの結果です。

**始める前に**：Drive の空きを 12GB 以上にしておいてください。保存のたびに古いファイルが Drive のゴミ箱へ移り、それも容量に数えられます。足りなくなったら、ゴミ箱を空にして、もう一度実行してください。

**注意**：Colab Pro は、タブを閉じたり、スマホやPCがスリープしたりすると止まります。
"""),
    code("""
# 設定（ふつうはこのままで大丈夫です）
import time; T0 = time.time()
RUN_NAME = 'set11_100m'      # Drive の ppo/ の下。同じ名前なら続きから
GOAL_GAMES = 100_000_000     # 目標の対局数
STEP_GAMES = 10_000_000      # この対局数ごとに強さを測り、モデルを残す
STOP_IF_FLAT = True          # 伸びが止まったら終える
SESSION_HOURS = 22           # 1回で回す時間の上限（Colab は最長24時間で切れるため、その前に保存して終える）
ENVS = 8192                  # 同時対戦数
LR, LR_END = 1e-4, 2e-5      # 学習率（1億局かけて下げる）
ENT, ENT_END = 0.005, 0.0005 # 新しい手を試す強さ（1億局かけて下げる）
DUEL_GAMES = 8000            # 強さを測る局数
SAVE_EVERY = 1000            # この更新回数ごとに保存（20〜30分ほど。細かくすると Drive のゴミ箱がすぐ増えます）
AUTO_DISCONNECT = True
NTFY_TOPIC = '__NTFY__'
NOTIFY_MINUTES = 120
""".replace("__NTFY__", NTFY_TOPIC)),
    code("""
# 1. マシンの確認
import os, subprocess, sys
!nproc; free -g | head -2
!nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo "GPU なし"
if os.cpu_count() < 8:
    raise SystemExit(f'CPU が {os.cpu_count()} コアしかありません。「ランタイム → ランタイムのタイプを変更」で L4 か A100 を選び直してください')
if subprocess.run(['nvidia-smi'], capture_output=True).returncode != 0:
    raise SystemExit('GPU がありません。「ランタイム → ランタイムのタイプを変更」で L4 か A100 を選んでください')
"""),
    code("""
# 2. Google Drive をつなぐ
from google.colab import drive
drive.mount('/content/drive')
import glob, hashlib, json, shutil
SWB = '/content/drive/MyDrive/swb'
RUN, RUN_DIR, LOGS, SRC = RUN_NAME, f'{SWB}/ppo/{RUN_NAME}', f'{SWB}/stage14/logs', '/content/s14'
STEPS = f'{RUN_DIR}/steps'
for d in (RUN_DIR, STEPS, LOGS, SRC, f'{SWB}/results', f'{SWB}/models'):
    os.makedirs(d, exist_ok=True)
STAMP = time.strftime('%Y%m%d_%H%M')
STATUS_FILE = f'{LOGS}/status.txt'
INIT = f'{RUN_DIR}/init.pt'
"""),
    code("# 2b. " + NOTIFY_CELL.strip("\n")),
    md("## スクリプト（実行するとファイルに書き出されるだけです）"),
    code("%%writefile /content/s14/train_decks_all.json\n" + (ROOT / "data" / "train_decks_all.json").read_text(encoding="utf-8")),
    code("%%writefile /content/s14/ranked_decks_s11.json\n" + (ROOT / "data" / "ranked_decks_s11.json").read_text(encoding="utf-8")),
    *[embed(n) for n in SCRIPTS],
    md("## A. 第11弾のカードが動くエンジンを用意する"),
    code("""
# swb-core を固定コミットで取得し、第11弾の部品とカードを足す
COMMIT = 'f6b67e82b28889f0355bb3f59b647ba340b7bbc5'
CORE, BUNDLE = '/content/core11', '/content/core11/data/bundle.json'
!rm -rf /content/swb-core && git clone -q https://github.com/SZBAI/swb-core /content/swb-core
!cd /content/swb-core && git checkout -q {COMMIT} && git apply {SRC}/set11_engine.patch
os.makedirs(f'{CORE}/data', exist_ok=True)
subprocess.run([sys.executable, 'set11_cards.py', '/content/swb-core/data/bundle.json', BUNDLE], cwd=SRC, check=True)

# ビルド（14デッキのノートで作ったものが Drive にあれば、それを使う）
TAG = hashlib.sha256(open(f'{SRC}/set11_engine.patch', 'rb').read()).hexdigest()[:10]
WHEELS = f'{SWB}/set11/wheels_{TAG}'
whl = glob.glob(f'{WHEELS}/swb_core-*.whl')
if not whl:
    !curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q
    os.environ['PATH'] = os.path.expanduser('~/.cargo/bin') + ':' + os.environ['PATH']
    !pip -q install 'maturin>=1.5,<2'
    !cd /content/swb-core && maturin build --release -o /content/wheels > /content/build.log 2>&1 || tail -30 /content/build.log
    whl = glob.glob('/content/wheels/swb_core-*.whl')
    assert whl, 'ビルドに失敗しました。上のエラーを見てください'
    os.makedirs(WHEELS, exist_ok=True); shutil.copy(whl[0], WHEELS)
!pip -q install --force-reinstall --no-deps {whl[0]}
!pip -q install onnx onnxruntime
subprocess.run([sys.executable, '-c', f"import swb_core as s; s.load_bundle('{BUNDLE}'); print('エンジンの準備ができました')"], check=True)
"""),
    code("""
# スクリプトを動かして、出力を表示しながら Drive のログにも書く
def run(script, *args, log=None):
    cmd = [sys.executable, '-u', '-B', script, *map(str, args)]
    print('$', ' '.join(cmd), flush=True)
    with open(f'{LOGS}/{log or script[:-3]}_{STAMP}.log', 'a') as lf, \\
            subprocess.Popen(cmd, cwd=SRC, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as p:
        for line in p.stdout:
            if 'Warning' in line or 'warn(' in line:
                continue
            print(line, end='', flush=True); lf.write(line); lf.flush()
    if p.returncode != 0:
        notify('段階14 が止まりました（Colab）', f'{script} が終了コード {p.returncode}。ログ: stage14/logs/', ['warning'])
        raise SystemExit(f'{script} が終了コード {p.returncode} で止まりました')

DECKS, HELD = f'{SRC}/decks14.json', f'{SRC}/held.json'
run('decks.py', '--bundle', BUNDLE, '--ranked', 'ranked_decks_s11.json', '--old', 'train_decks_all.json', '--out', DECKS, '--held-out', HELD)
run('start.py', '--swb', SWB, '--bundle', BUNDLE, '--out', INIT)   # 始めるモデルを Drive から選ぶ（2回目からは何もしない）
"""),
    md("## B. 対戦して学ぶ"),
    code("""
def games_done():
    h = read_jsonl(f'{RUN_DIR}/progress.jsonl', last=1)
    return h[0]['games'] if h else 0

def measure(k, games):   # k 番目の区切りのモデルを残し、始めのモデル・1つ前の区切りと戦わせる
    me = f'{STEPS}/step{k:03d}.pt'
    if not os.path.exists(me):
        shutil.copyfile(f'{RUN_DIR}/policy_latest.pt', me + '.tmp'); os.replace(me + '.tmp', me)
    before = f'{STEPS}/step{k - 1:03d}.pt'
    row = {'step': k, 'games': games}
    for name, decks, kinds, foe in (('start', DECKS, 'ranked', INIT), ('start_held', HELD, 'held', INIT), ('prev', DECKS, 'ranked', before if os.path.exists(before) else INIT)):
        out = f'{SRC}/duel_{name}.json'
        run('duel.py', '--core', CORE, '--decks', decks, '--kinds', kinds, '--a', me, '--b', foe, '--games', DUEL_GAMES, '--out', out)
        r = json.load(open(out)); row[name] = [r['win_rate'], r['stderr']]
    run('export.py', me, f'{SRC}/step.onnx')
    row['onnx'] = f'stage14_{RUN_NAME}_{games / 1e6:.0f}M.onnx'
    shutil.copyfile(f'{SRC}/step.onnx', f'{SWB}/results/{row["onnx"]}')
    with open(f'{RUN_DIR}/steps.jsonl', 'a') as f:
        f.write(json.dumps(row) + '\\n')

def table():
    pct = lambda x: f'{x[0]:.1%} ± {x[1]:.1%}'
    rows = read_jsonl(f'{RUN_DIR}/steps.jsonl')
    return '\\n'.join(['対局数｜始めのモデルに｜始めのモデルに（知らないデッキ）｜1つ前の区切りに'] +
                     [f"{r['games'] / 1e6:.0f}M｜{pct(r['start'])}｜{pct(r['start_held'])}｜{pct(r['prev'])}" for r in rows])

def flat():   # 4,000万局より後で、3回続けて伸びが見えない（1つ前に平均 50.5% 以下）
    rows = read_jsonl(f'{RUN_DIR}/steps.jsonl')
    return STOP_IF_FLAT and len(rows) >= 3 and rows[-1]['games'] >= 0.4 * GOAL_GAMES and sum(r['prev'][0] for r in rows[-3:]) / 3 <= 0.505

DEADLINE, REASON = T0 + SESSION_HOURS * 3600, ''
notify('段階14 対戦の学習を開始（Colab）', f'通算 {games_done() / 1e6:.1f}M 局から', ['rocket'])
with Reporter(DEADLINE):
    while True:
        g = games_done()
        k = int(g // STEP_GAMES)
        if k and k not in [r['step'] for r in read_jsonl(f'{RUN_DIR}/steps.jsonl')]:
            measure(k, g)
            print(table()); notify(f'段階14 {g / 1e6:.0f}M 局', table().splitlines()[-1], ['chart_with_upwards_trend'])
        if g >= GOAL_GAMES:
            REASON = '目標の対局数に届きました'; break
        if flat():
            REASON = '伸びが止まったので終えました'; break
        left = (DEADLINE - time.time()) / 60
        if left < 5:
            REASON = f'{SESSION_HOURS} 時間たったので、保存して終えました。続きは、もう一度「すべてのセルを実行」で進みます'; break
        run('train_ppo.py', '--core', CORE, '--init', INIT, '--ckpt', RUN_DIR, '--decks', DECKS, '--my-decks', DECKS, '--deck-weighting', 'uniform',
            '--envs', ENVS, '--lr', LR, '--lr-end', LR_END, '--ent-start', ENT, '--ent-end', ENT_END, '--anneal-games', GOAL_GAMES, '--warmup', 200,
            '--pfsp', 1, '--opp-value', 1, '--snapshot-every', 1000, '--pool-max', 45, '--eval-every', 1000000, '--save-every', SAVE_EVERY, '--log-every', 100,
            '--oracle-critic', 1, '--value-distill', 0.5, '--critic-warmup', 30, '--threat-aux', 0.1, '--upgo', 0.5,
            '--max-games', min(GOAL_GAMES, (k + 1) * STEP_GAMES), '--max-minutes', f'{left:.1f}', '--torch-threads', 2)
print(REASON)
"""),
    md("## C. 結果"),
    code("""
# この表を貼って返してください。モデルは Drive の swb/results/stage14_*.onnx にあります
try:
    text = f'{REASON}（通算 {games_done() / 1e6:.1f}M 局）\\n{table()}'
    print(text); write_status('終了', text); notify('段階14 終了（Colab）', text, ['white_check_mark'])
finally:
    if AUTO_DISCONNECT:
        from google.colab import runtime
        drive.flush_and_unmount()
        print('ランタイムを切ります（結果は Drive に保存済み）')
        runtime.unassign()
"""),
]

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "L4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = HERE / "stage14_100m_colab.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(out)
