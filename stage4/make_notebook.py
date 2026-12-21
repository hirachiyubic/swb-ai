"""stage4_colab.ipynb を作る。スクリプト本体は埋め込むので、スクリプトを直したらこれを実行し直す。

    python -B stage4/make_notebook.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "stage3"))
from notebook_common import NOTIFY_CELL, RUN_LOGGED  # noqa: E402

NTFY_TOPIC = "swb-ppo-p2yfusaf62cz"  # 段階3と同じ宛先


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


def embed(path: Path, name: str | None = None):
    return code(f"%%writefile /content/{name or path.name}\n" + path.read_text(encoding="utf-8"))


cells = [
    md("""
# 段階4：AlphaZero 型（探索が選んだ手から学ぶ）

**L4 GPU ランタイム**を選び、下の「設定」を必要なら変えてから「ランタイム → すべてのセルを実行」を押すだけです。

1 周の流れ（`GAMES_PER_ITER` 局ごと）:
1. **対局づくり**：今のモデル（王者）を探索 Bot に組み込み（葉の評価をモデルの価値に）、両方の席をその探索で打たせる。
   探索が選んだ手と手ごとの評価、局の結果を棋譜にする。自分はナイトメア固定、相手は 21 デッキ（苦手 4 クラスは 2 倍）。
2. **学習**：王者の重みから、探索の手の分布（方策）と局の結果（価値）を学ぶ。直近 `WINDOW` 周ぶんの棋譜を使う。
3. **置き換え判定**：新モデルを探索に入れた側が、王者を探索に入れた側に `GATE` 以上勝ったら新しい王者にする。
4. **記録**：モデル単体と「探索＋モデル」を、それぞれ探索 Bot（2/8）と対戦させて勝率を残す（これまでの 54.3%・75.7% と比べる数字）。

- `TOTAL_MINUTES` の中で周回し、時間が来たら保存して止まり、**ランタイムを自動で切ります**。
- すべて Drive の `MyDrive/swb/exit/<RUN>/` に保存。**切れても「すべてのセルを実行」をもう一度押せば続きから**（作りかけの棋譜も続きから）。
- 王者は `exit/<RUN>/champion.pt` と `champion.onnx`（C# の `--model` / `--value-model` にそのまま使える）。
- 進み具合は ntfy でスマホに届きます（段階3と同じ宛先）。ログは Drive の `exit/logs/`。

**速さ**：対局づくりは CPU の探索がほぼすべての時間を使い、GPU はほとんど待っています（GPU を速くしても対局づくりは速くなりません）。
A100 と L4 はどちらも 12 コアなので対局づくりの速さは同じで、L4 のほうがコンピューティングユニットの消費がずっと少なく済みます。
速くしたいときは、**`stage4_helper_colab.ipynb`（助っ人）を CPU ランタイムで別に開いて**、対局づくりを分担させてください（同じ `RUN` 名で。何台でも足せます）。

**注意**：Colab Pro はタブを閉じたり PC がスリープしたりすると止まります。タブを開いたまま出かけてください。
"""),
    code("""
# 設定（必要なら変えてから「すべてのセルを実行」）
import time; T0 = time.time()
RUN = 'az_v1'            # 名前。同じ名前なら前回の続きから
MY_DECK = 'Nightmare-Champ'
INIT = ''                # 最初の王者。空なら Drive の ppo/ から一番新しい policy_latest.pt（.onnx も可）
TOTAL_MINUTES = 480      # 今回使う時間（8 時間）。過ぎたら保存して止める
GAMES_PER_ITER = 12000   # 1 周の対局数（L4 で 3〜4 時間の見込み）
WINDOW = 2               # 学習に使う棋譜（直近の周の数）
BOOST = '1,4,5,6:2'      # 相手クラスの倍率（1 エルフ・4 ドラゴン・5 ナイトメア・6 ビショップを 2 倍）。'' で段階3と同じ比率
WORLDS, BEAM = 2, 8      # 対局づくりの探索の強さ（2/8 は探索 Bot の既定）
ALPHA = 1.0              # 探索の葉の評価でのモデルの重み（1 = モデルだけ）
PRIOR_K = 0              # >0 なら最初の手をモデルの方策の上位 k 手に絞る（4 で約 1.5 倍速いが、探索がモデルの誤りを直しにくくなる）
EPOCHS = 12              # 1 周の学習のエポック数の上限（検証の損失が 3 エポック良くならなければ打ち切る）
RETRY_TRAIN = False      # True: 直前の周が置き換えにならなかったとき、その周の学習と判定を今の設定でやり直す（1 回だけ。終わったら False に戻す）
MAX_ITERS = 0            # 今回回す周の上限（0 = 時間いっぱい）
GATE = 0.53              # 置き換えの基準（新モデル側の勝率）
GATE_PAIRS = 126         # 置き換え判定の対局（先後入れ替えで 2 倍＝252 局）
EVAL_PAIRS = 42          # 記録用の評価（84 局ずつ）
AUTO_DISCONNECT = True
NTFY_TOPIC = '__NTFY__'  # スマホ通知の宛先。'' で通知なし
NOTIFY_MINUTES = 60
""".replace("__NTFY__", NTFY_TOPIC)),
    code("""
# 1. マシンの確認（対局づくりは CPU の探索が律速、モデルの計算は GPU）
import os
!nproc; free -g | head -2
!nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo "GPU なし（CPU ランタイム）"
if os.cpu_count() < 8:
    raise SystemExit(f'CPU が {os.cpu_count()} コアしかありません。「ランタイム → ランタイムのタイプを変更」で L4 GPU を選び直してください')
"""),
    code("""
# 2. Google Drive をつなぐ
from google.colab import drive
drive.mount('/content/drive')
import os, glob, time, json
SWB = '/content/drive/MyDrive/swb'
RUN_DIR, LOGS = f'{SWB}/exit/{RUN}', f'{SWB}/exit/logs'
for d in (f'{SWB}/wheels', f'{SWB}/results', RUN_DIR, LOGS):
    os.makedirs(d, exist_ok=True)
STAMP = time.strftime('%Y%m%d_%H%M')
STATUS_FILE, SRC = f'{LOGS}/{RUN}_status.txt', '/content'
"""),
    code("# 2b. " + NOTIFY_CELL.strip("\n") + """

# 段階4用の途中経過（state.json と、いま書いているログの最後の行）
CUR_LOG = {'path': None}
def status_text(train_start=None, deadline=None):
    lines = [f'経過 {hm(time.time() - T0)}' + (f'・残り {hm(deadline - time.time())}' if deadline else '')]
    try:
        stt = json.load(open(f'{RUN_DIR}/state.json'))
        lines.append(f"周 {stt['iter']}・王者 {stt['champion_name']}・段階 {stt.get('phase', '')}")
        if stt.get('history'):
            h = stt['history'][-1]
            lines.append(f"直近の判定（周 {h['iter']}）: 王者に {h['gate']:.1%}" + ('→ 置き換え' if h['promoted'] else '→ そのまま')
                         + (f"｜単体 {h['alone']:.1%}" if h.get('alone') is not None else '') + (f"・探索込み {h['search']:.1%}" if h.get('search') is not None else ''))
    except Exception:
        pass
    if CUR_LOG['path'] and os.path.exists(CUR_LOG['path']):
        tail = [l for l in open(CUR_LOG['path']).read().splitlines() if l.strip()][-1:]
        lines += [t[:200] for t in tail]
    return '\\n'.join(lines)
"""),
    code("""
# 3. swb-core を固定コミットで取得（2.1.0-rc.3、段階0〜3と同じ）
COMMIT = 'f6b67e82b28889f0355bb3f59b647ba340b7bbc5'
!rm -rf /content/swb-core && git clone -q https://github.com/SZBAI/swb-core /content/swb-core
!cd /content/swb-core && git checkout -q {COMMIT} && git log -1 --format='%H %ad'
"""),
    code("""
# 4. Drive に保存した wheel を入れる（無ければビルドして保存、数分）
whl = sorted(glob.glob(f'{SWB}/wheels/swb_core-2.1.0rc3-*.whl'))
if not whl:
    !curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q
    os.environ['PATH'] = os.path.expanduser('~/.cargo/bin') + ':' + os.environ['PATH']
    !pip -q install 'maturin>=1.5,<2'
    !cd /content/swb-core && maturin build --release -o {SWB}/wheels
    whl = sorted(glob.glob(f'{SWB}/wheels/swb_core-2.1.0rc3-*.whl'))
!pip -q install --force-reinstall --no-deps {whl[-1]}
!pip -q install onnx onnxruntime
import swb_core; print('swb_core OK', hasattr(swb_core, 'NetServer'))
"""),
    md("## スクリプト（実行するとファイルに書き出されるだけです）"),
    code("%%writefile /content/opponent_decks.json\n" + (ROOT / "data" / "opponent_decks.json").read_text(encoding="utf-8")),
    embed(ROOT / "stage2" / "train_bc.py"),
    embed(ROOT / "stage3" / "train_ppo.py"),
    embed(ROOT / "stage3" / "eval_ppo.py"),
    embed(HERE / "exit_common.py"),
    embed(HERE / "gen_exit.py"),
    embed(HERE / "train_exit.py"),
    embed(HERE / "eval_exit.py"),
    md("## 周回（対局づくり → 学習 → 置き換え判定 → 記録）"),
    code(RUN_LOGGED.strip("\n") + """

import sys, shutil, torch
import numpy as np
from pathlib import Path
sys.path.insert(0, '/content')
from exit_common import load_model, policy_ckpt, atomic_save, export_onnx
CORE = ['--core', '/content/swb-core']
DECKS = ['--decks', '/content/opponent_decks.json', '--my-deck', MY_DECK]
DEADLINE = T0 + TOTAL_MINUTES * 60
state_path = f'{RUN_DIR}/state.json'

def save_state():
    tmp = state_path + '.tmp'
    json.dump(state, open(tmp, 'w'), ensure_ascii=False, indent=1)
    os.replace(tmp, state_path)

def set_champion(src, name):
    net = load_model(src)
    atomic_save(policy_ckpt(net, {'name': name}), Path(f'{RUN_DIR}/champion.pt'))
    export_onnx(net, f'{RUN_DIR}/champion.onnx')
    state['champion_name'] = name

def left_min():
    return (DEADLINE - time.time()) / 60

def run(name, cmd):
    log = f'{LOGS}/{RUN}_{name}_{STAMP}.log'
    CUR_LOG['path'] = log
    return run_logged([sys.executable, '-B'] + cmd, log)

if os.path.exists(state_path):
    state = json.load(open(state_path))
    print('続きから:', json.dumps({k: v for k, v in state.items() if k != 'history'}, ensure_ascii=False))
else:
    if not INIT:
        cands = sorted(glob.glob(f'{SWB}/ppo/*/policy_latest.pt'), key=os.path.getmtime)
        if not cands:
            raise SystemExit('INIT が空で、Drive の ppo/ に policy_latest.pt もありません。INIT に .pt か .onnx のパスを入れてください')
        INIT = cands[-1]
    print('最初の王者:', INIT)
    state = {'iter': 1, 'phase': 'gen', 'champion_name': 'init', 'init': INIT, 'history': []}
    set_champion(INIT, 'init')
    save_state()

if RETRY_TRAIN and state['history'] and not state['history'][-1]['promoted'] and state['phase'] == 'gen':
    last = state['history'].pop()
    state['iter'], state['phase'] = last['iter'], 'train'
    save_state()
    print(f"周 {last['iter']} の学習と判定をやり直します（前回の判定 {last['gate']:.1%}）。次の周の作りかけの棋譜は残り、その後で続きから", flush=True)
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'GPU なし'
notify(f'{RUN} 開始（段階4・Colab）', f"周 {state['iter']}（{state['phase']}）から｜王者 {state['champion_name']}｜{hm(TOTAL_MINUTES * 60)}｜CPU {os.cpu_count()} コア・{gpu}", ['rocket'])
stop = None
first_iter = state['iter']
with Reporter(DEADLINE):
    while stop is None:
        k = state['iter']
        if MAX_ITERS and k >= first_iter + MAX_ITERS:
            stop = f'MAX_ITERS（{MAX_ITERS} 周）に達した'; break
        it = f'{RUN_DIR}/iter_{k:03d}'
        os.makedirs(it, exist_ok=True)
        if state['phase'] == 'gen':
            budget = left_min() - 50   # 学習・判定・記録のぶんを残す
            if budget < 30:
                stop = '時間切れ（対局づくりの前）'; break
            # 助っ人ノートブック（stage4_helper_colab.ipynb）は state.json の gen_args を読んで同じ設定で手伝う
            state['gen_args'] = {'target_games': GAMES_PER_ITER, 'worlds': WORLDS, 'beam': BEAM, 'alpha': ALPHA, 'boost': BOOST,
                                 'prior_k': PRIOR_K, 'my_deck': MY_DECK}
            save_state()
            rc = run(f'gen{k:03d}', ['gen_exit.py', *CORE, *DECKS, '--model', f'{RUN_DIR}/champion.pt', '--out', f'{it}/data',
                                     '--target-games', str(GAMES_PER_ITER), '--max-minutes', f'{budget:.0f}', '--worlds', str(WORLDS),
                                     '--beam', str(BEAM), '--alpha', str(ALPHA), '--boost', BOOST, '--prior-k', str(PRIOR_K), '--seed', str(k)])
            if rc != 0:
                stop = f'対局づくりが失敗（終了コード {rc}）'; break
            have = sum(int(np.load(f)['n_games']) for f in glob.glob(f'{it}/data/shard_*.npz'))
            if have < GAMES_PER_ITER * 0.98:
                stop = f'時間切れ（周 {k} の対局 {have:,} / {GAMES_PER_ITER:,}。次回この続きから）'; break
            state['phase'] = 'train'; save_state()
        if state['phase'] == 'train':
            data = ','.join(f'{RUN_DIR}/iter_{j:03d}/data' for j in range(k, max(0, k - WINDOW), -1) if os.path.isdir(f'{RUN_DIR}/iter_{j:03d}/data'))
            rc = run(f'train{k:03d}', ['train_exit.py', '--data', data, '--init', f'{RUN_DIR}/champion.pt', '--out', f'{it}/train', '--epochs', str(EPOCHS)])
            if rc != 0:
                stop = f'学習が失敗（終了コード {rc}）'; break
            state['phase'] = 'gate'; save_state()
        if state['phase'] == 'gate':
            if left_min() < 15:
                stop = '時間切れ（判定の前。次回は判定から）'; break
            rc = run(f'gate{k:03d}', ['eval_exit.py', *CORE, *DECKS, '--a', f'{it}/train/best.pt', '--b', f'{RUN_DIR}/champion.pt',
                                      '--pairs', str(GATE_PAIRS), '--worlds', str(WORLDS), '--beam', str(BEAM), '--alpha', str(ALPHA), '--out', f'{it}/gate.json'])
            if rc != 0:
                stop = f'判定が失敗（終了コード {rc}）'; break
            gate = json.load(open(f'{it}/gate.json'))
            promoted = gate['win_rate'] >= GATE
            rec = {'iter': k, 'gate': gate['win_rate'], 'promoted': promoted, 'challenger_vs': state['champion_name']}
            if promoted:
                shutil.copy(f'{it}/train/best.pt', f'{it}/model.pt')
                set_champion(f'{it}/model.pt', f'iter_{k:03d}')
            state['history'].append(rec)
            state['phase'] = 'record'; save_state()
        if state['phase'] == 'record':
            rec = state['history'][-1]
            if left_min() > 12:   # 記録は時間があるときだけ（王者を、探索 Bot 2/8 と比べる）
                run(f'alone{k:03d}', ['eval_ppo.py', *CORE, '--decks', '/content/opponent_decks.json', '--my-deck', MY_DECK,
                                      '--model', f'{RUN_DIR}/champion.pt', '--pairs', str(EVAL_PAIRS), '--opponents', 'teacher:2:8', '--out', f'{it}/alone.json'])
                if os.path.exists(f'{it}/alone.json'):
                    r = list(json.load(open(f'{it}/alone.json'))['models'].values())[0]['teacher:2:8']
                    rec['alone'], rec['alone_by_class'] = r['win_rate'], r['by_class']
            if left_min() > 12:
                run(f'search{k:03d}', ['eval_exit.py', *CORE, *DECKS, '--a', f'{RUN_DIR}/champion.pt', '--b', 'teacher',
                                       '--pairs', str(EVAL_PAIRS), '--alpha', str(ALPHA), '--out', f'{it}/search.json'])
                if os.path.exists(f'{it}/search.json'):
                    r = json.load(open(f'{it}/search.json'))
                    rec['search'], rec['search_by_class'] = r['win_rate'], r['by_class']
            rec['champion'] = state['champion_name']
            state['iter'], state['phase'] = k + 1, 'gen'; save_state()
            msg = (f"王者に {rec['gate']:.1%} → {'置き換え' if rec['promoted'] else 'そのまま'}（王者 {state['champion_name']}）"
                   + (f"\\nモデル単体 対 探索 Bot: {rec['alone']:.1%}" if 'alone' in rec else '')
                   + (f"\\n探索＋モデル 対 探索 Bot: {rec['search']:.1%}" if 'search' in rec else ''))
            notify(f'{RUN} 周 {k} 完了', msg, ['white_check_mark' if rec['promoted'] else 'repeat'])
"""),
    md("## まとめ（Drive に保存して表示。この出力を貼って返してください）。そのあとランタイムを切る"),
    code("""
try:
    state = json.load(open(state_path))
    summary = {'run': RUN, 'stopped': stop, 'next_iter': state['iter'], 'phase': state['phase'], 'champion': state['champion_name'],
               'history': state['history']}
    if os.path.exists(f'{RUN_DIR}/champion.onnx'):
        shutil.copy(f'{RUN_DIR}/champion.onnx', f"{SWB}/results/exit_{RUN}_{state['champion_name']}.onnx")
    path = f'{SWB}/results/stage4_{RUN}_{STAMP}.json'
    json.dump(summary, open(path, 'w'), ensure_ascii=False, indent=2)
    print(path); print(json.dumps(summary, ensure_ascii=False, indent=1))
    write_status('止めました', f'{stop}\\n' + status_text())
    notify(f'{RUN} 止めました（段階4・Colab）', f'{stop}\\n' + status_text(), ['stop_sign'])
except Exception as e:
    notify(f'{RUN} まとめで失敗（段階4・Colab）', f'{type(e).__name__}: {e}', ['warning'])
    raise
finally:
    if AUTO_DISCONNECT:
        from google.colab import runtime
        drive.flush_and_unmount()
        print('ランタイムを切ります（結果は Drive に保存済み）')
        runtime.unassign()
"""),
]

helper = [
    md("""
# 段階4の助っ人：対局づくりだけを分担する

本体（`stage4_colab.ipynb`）と**同じ `RUN` 名**にして、別のランタイムで「すべてのセルを実行」します。
本体が対局づくり（phase = gen）の間、同じ王者・同じ設定で対局を作り、Drive の同じフォルダ（`exit/<RUN>/iter_NNN/data/`）に書きます。
本体も助っ人も、フォルダ全体の局数が目標に達したら止まるので、台数を増やすほど 1 周が短くなります。本体が学習・判定をしている間は待ちます。

- **おすすめは CPU ランタイムのハイメモリ（8 コア）**：GPU は要りません（モデルの計算も CPU でします）。コンピューティングユニットの消費は GPU ランタイムよりずっと少なく済みます。
  GPU ランタイム（T4・L4 など）でも動き、そのときはモデルの計算を GPU でします。
- 速さの目安は「コア数に比例」。本体の L4/A100（12 コア）に 8 コアの助っ人を 2 台足すと、およそ 2 倍の見込み（推測、モデルの計算を CPU でするぶん 1 台あたりは少し遅い）。
- 設定（探索の強さ・相手の比率など）は本体が `state.json` に書いたものを使うので、ここで合わせる必要はありません。
- `TOTAL_MINUTES` が過ぎるか、本体が止まって 90 分たったら、ランタイムを自動で切ります。
"""),
    code("""
# 設定
import time; T0 = time.time()
RUN = 'az_v1'            # 本体と同じ名前
TOTAL_MINUTES = 480      # この助っ人を動かす時間
IDLE_STOP_MINUTES = 90   # 本体の state.json がこの時間更新されず、対局づくりでもなければ止める（学習・判定の時間より長く）
AUTO_DISCONNECT = True
"""),
    code("""
# 1. マシンの確認と Drive
import os, glob, json, sys, subprocess, shutil
!nproc; free -g | head -2
from google.colab import drive
drive.mount('/content/drive')
SWB = '/content/drive/MyDrive/swb'
RUN_DIR, LOGS = f'{SWB}/exit/{RUN}', f'{SWB}/exit/logs'
os.makedirs(LOGS, exist_ok=True)
if not os.path.exists(f'{RUN_DIR}/state.json'):
    raise SystemExit(f'{RUN_DIR}/state.json がありません。本体（stage4_colab.ipynb）を先に始めてください')
STAMP = time.strftime('%Y%m%d_%H%M')
"""),
    *[c for c in cells if c["cell_type"] == "code" and ("COMMIT = " in "".join(c["source"]) or "wheel を入れる" in "".join(c["source"]))],
    code("%%writefile /content/opponent_decks.json\n" + (ROOT / "data" / "opponent_decks.json").read_text(encoding="utf-8")),
    embed(ROOT / "stage2" / "train_bc.py"),
    embed(HERE / "exit_common.py"),
    embed(HERE / "gen_exit.py"),
    code("""
# 2. 本体が対局づくりの間、同じ周の対局を作る
import socket
host = socket.gethostname()
def state():
    try:
        return json.load(open(f'{RUN_DIR}/state.json'))
    except Exception:
        return None
def left_min():
    return TOTAL_MINUTES - (time.time() - T0) / 60
done_iters, idle_since = set(), time.time()
while left_min() > 10:
    stt = state()
    if stt and stt.get('phase') == 'gen' and stt['iter'] not in done_iters:
        k, ga = stt['iter'], stt.get('gen_args', {})
        it = f'{RUN_DIR}/iter_{k:03d}'
        os.makedirs(f'{it}/data', exist_ok=True)
        shutil.copy(f'{RUN_DIR}/champion.pt', '/content/champion.pt')   # 読んでいる途中に本体が置き換えないよう手元に写す
        log = f'{LOGS}/{RUN}_helper_{host}_gen{k:03d}_{STAMP}.log'
        cmd = [sys.executable, '-B', 'gen_exit.py', '--core', '/content/swb-core', '--decks', '/content/opponent_decks.json',
               '--my-deck', ga.get('my_deck', 'Nightmare-Champ'), '--model', '/content/champion.pt', '--out', f'{it}/data',
               '--target-games', str(ga.get('target_games', 12000)), '--max-minutes', f'{left_min() - 5:.0f}',
               '--worlds', str(ga.get('worlds', 2)), '--beam', str(ga.get('beam', 8)), '--alpha', str(ga.get('alpha', 1.0)),
               '--boost', ga.get('boost', '1,4,5,6:2'), '--prior-k', str(ga.get('prior_k', 0)), '--seed', str(1000 + k)]
        print(f'周 {k} の対局づくりを手伝います', flush=True)
        with open(log, 'a') as lf, subprocess.Popen(cmd, cwd='/content', stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as p:
            for line in p.stdout:
                if 'Warning' not in line:
                    print(line, end='', flush=True); lf.write(line); lf.flush()
        done_iters.add(k)   # 目標に達した（か時間切れ）。次の周まで待つ
        idle_since = time.time()
        continue
    mtime = os.path.getmtime(f'{RUN_DIR}/state.json')
    if time.time() - max(mtime, idle_since) > IDLE_STOP_MINUTES * 60:
        print('本体が止まっているようなので終わります'); break
    time.sleep(60)
print('助っ人を終わります')
if AUTO_DISCONNECT:
    from google.colab import runtime
    drive.flush_and_unmount()
    runtime.unassign()
"""),
]
hnb = {"cells": helper, "metadata": {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                     "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
(HERE / "stage4_helper_colab.ipynb").write_text(json.dumps(hnb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(HERE / "stage4_helper_colab.ipynb")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
out = HERE / "stage4_colab.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(out)
