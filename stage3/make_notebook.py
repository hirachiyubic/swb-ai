"""stage3_colab.ipynb を作る。スクリプト本体は埋め込むので、スクリプトを直したらこれを実行し直す。

    python -B stage3/make_notebook.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from notebook_common import NOTIFY_CELL, RUN_LOGGED  # noqa: E402

NTFY_TOPIC = "swb-ppo-p2yfusaf62cz"  # Kaggle 版と同じ宛先


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


def embed(path: Path, name: str | None = None):
    return code(f"%%writefile /content/{name or path.name}\n" + path.read_text(encoding="utf-8"))


cells = [
    md("""
# 段階3：PPO 自己対戦 — BC の方策から始めて強くする

**L4 GPU ランタイム**を選び、下の「設定」を必要なら変えてから「ランタイム → すべてのセルを実行」を押すだけです。

- 段階2の BC の `best.pt` から始め、swb-core の自己対戦で PPO 学習します（Kaggle ポケカAIコンペ上位の設定に合わせています）。
  - 報酬は勝ち負けだけ（+1 / −1）。相手は「今の自分」80%・「過去の自分」20%。相手デッキは SV AiRENA 上位 21 デッキ。
- `TRAIN_MINUTES` 分たったら保存して止まり、そのあと探索 Bot（Teacher）との対戦で強さを測り（12 コアで数分）、**ランタイムを自動で切ります**（コンピューティングユニットの無駄づかいを防ぐ）。
- すべて Drive の `MyDrive/swb/ppo/<RUN>/` に保存されます。**切れても「すべてのセルを実行」をもう一度押せば続きから**学習します。
- 進み具合は ntfy でスマホに届きます（下の注意を参照）。Drive の `ppo/logs/` のログでも見られます。

**見るところ**：50 更新ごとの行の「局/秒」（L4 なら 1,500 前後の見込み）と、200 更新ごとの「定点評価」（BC・少し前の自分・ランダムへの勝率）。
勝率が平らになっても、すぐには止めないでください（上位チームは長い停滞のあとに伸びています）。

**注意**：Colab Pro はタブを閉じたり PC がスリープしたりすると止まります。タブを開いたまま出かけてください。

**スマホ通知**：開始・1 時間ごと・終了・失敗を ntfy に送ります（`NTFY_TOPIC` をアプリで購読。Kaggle 版と同じ宛先）。同じ内容は Drive の `ppo/logs/<RUN>_status.txt` にも書きます。
"""),
    code("""
# 設定（必要なら変えてから「すべてのセルを実行」）
import time; T0 = time.time()
RUN = 'nm_v1'            # 学習の名前。同じ名前なら前回の続きから。設定を大きく変えるときは名前を変える（別フォルダに保存）
MY_DECK = 'Nightmare-Champ'  # 自分のデッキ（opponent_decks.json の agent 名か nemesis）
TRAIN_MINUTES = 480      # 今回の学習時間（8 時間）。過ぎたら保存して評価に進む。同じ RUN で実行し直すと続きから
ENVS = 8192              # 同時対戦数。L4（12 コア）では 8,192 で対局と推論を重ねるのが一番速かった（速度スレッドの実測）
LEARN = 'both'           # 'both' = 自己対戦は両方の席を学習（いろいろなデッキを覚える） / 'mine' = 自分のデッキだけ（特化）
BC_INIT = ''             # 空なら Drive の bc/ckpt から一番新しい best.pt を自動で使う
EVAL_PAIRS = 42          # 最後の評価の対局数（先後入れ替えで 2 倍、21 デッキに 2 ペアずつ）。12 コアで数分
AUTO_DISCONNECT = True   # 全部終わったらランタイムを切る（結果は Drive に保存済み）
NTFY_TOPIC = '__NTFY__'  # スマホ通知の宛先（ntfy アプリでこの名前を購読）。'' で通知なし
NOTIFY_MINUTES = 60      # 途中経過を通知する間隔（分）
""".replace("__NTFY__", NTFY_TOPIC)),
    code("""
# 1. マシンの確認（この学習は CPU の対局が律速。L4 なら 12 コア。2 コアのランタイムだと 4 倍ほど遅いので止める）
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
import os, glob, time
SWB = '/content/drive/MyDrive/swb'
RUN_DIR, LOGS = f'{SWB}/ppo/{RUN}', f'{SWB}/ppo/logs'
for d in (f'{SWB}/wheels', f'{SWB}/results', RUN_DIR, LOGS):
    os.makedirs(d, exist_ok=True)
STAMP = time.strftime('%Y%m%d_%H%M')
STATUS_FILE, SRC = f'{LOGS}/{RUN}_status.txt', '/content'
"""),
    code("# 2b. " + NOTIFY_CELL.strip("\n")),
    code("""
# 3. swb-core を固定コミットで取得（2.1.0-rc.3、段階0〜2と同じ）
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
import swb_core; print('swb_core OK')
"""),
    code("""
# 5. 開始点（BC の best.pt）を決める
if not BC_INIT:
    cands = sorted(glob.glob(f'{SWB}/bc/ckpt/*/best.pt'), key=os.path.getmtime)
    BC_INIT = cands[-1] if cands else ''
resume = os.path.exists(f'{RUN_DIR}/last.pt')
if resume:
    print('続きから再開します:', RUN_DIR)
elif BC_INIT:
    print('BC から始めます:', BC_INIT)
else:
    raise SystemExit('bc/ckpt に best.pt がありません。先に段階2（stage2_all_colab.ipynb）を回してください')
"""),
    md("## スクリプト（実行するとファイルに書き出されるだけです）"),
    code("%%writefile /content/opponent_decks.json\n" + (ROOT / "data" / "opponent_decks.json").read_text(encoding="utf-8")),
    embed(ROOT / "stage2" / "train_bc.py"),
    embed(ROOT / "stage6" / "plus.py"),
    embed(HERE / "train_ppo.py"),
    embed(HERE / "eval_ppo.py"),
    md("## A. PPO 学習（`TRAIN_MINUTES` 分）"),
    code(RUN_LOGGED.strip("\n") + """

import sys, torch
start_upd = torch.load(f'{RUN_DIR}/last.pt', map_location='cpu', weights_only=False)['update'] if resume else 0
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'GPU なし'
notify(f'{RUN} 開始（Colab）', f"{'続きから（更新 ' + format(start_upd, ',') + ' 回）' if resume else 'BC から'}｜学習 {hm(TRAIN_MINUTES * 60)}｜"
       f"CPU {os.cpu_count()} コア・{gpu}｜同時対戦 {ENVS:,}", ['rocket'])
cmd = [sys.executable, '-B', 'train_ppo.py', '--core', '/content/swb-core', '--init', BC_INIT, '--ckpt', RUN_DIR,
       '--decks', '/content/opponent_decks.json', '--my-deck', MY_DECK, '--envs', str(ENVS), '--learn', LEARN,
       '--max-minutes', str(TRAIN_MINUTES), '--log-every', '50']
with Reporter(time.time() + TRAIN_MINUTES * 60):
    train_rc = run_logged(cmd, f'{LOGS}/{RUN}_train_{STAMP}.log')
if train_rc != 0:   # 止めずに評価・保存・切断へ進む（ランタイムを残さないため）
    write_status('学習が失敗', status_text())
    notify(f'{RUN} 学習が止まりました（Colab）', f'終了コード {train_rc}。ログ: ppo/logs/{RUN}_train_{STAMP}.log\\n' + status_text(), ['warning'])
"""),
    md("## B. 評価（探索 Bot に、21 デッキ・先後入れ替え。PPO 最新と開始時の BC を同じ対局で比べる）"),
    code("""
models = ','.join(f'{RUN_DIR}/{m}' for m in ('policy_latest.pt', 'anchor.pt') if os.path.exists(f'{RUN_DIR}/{m}'))
!cd /content && python -B eval_ppo.py --core /content/swb-core --model {models} --my-deck {MY_DECK} --decks /content/opponent_decks.json --pairs {EVAL_PAIRS} --opponents teacher:2:8 --out /content/eval.json 2>&1 | tee -a {LOGS}/{RUN}_eval_{STAMP}.log
"""),
    code("""
# 結果をまとめて Drive に保存し、表示（この出力を貼って返してください）。そのあとランタイムを切る
import json
try:
    hist = [json.loads(l) for l in open(f'{RUN_DIR}/history.jsonl')]
    evals = [json.loads(l) for l in open(f'{RUN_DIR}/eval.jsonl')] if os.path.exists(f'{RUN_DIR}/eval.jsonl') else []
    ev = json.load(open('/content/eval.json')) if os.path.exists('/content/eval.json') else {'models': {}}
    name = {'policy_latest.pt': 'ppo_latest', 'policy_best.pt': 'ppo_best', 'anchor.pt': 'bc'}
    summary = {'run': RUN, 'updates': hist[-1]['update'], 'games': hist[-1]['games'], 'samples': hist[-1]['samples'],
               'last': {k: round(hist[-1][k], 4) for k in ('ent', 'kl', 'clipfrac', 'explained_var')},
               'checkpoints': [{'update': e['update'], 'vs_bc': e['vs_bc']['win_rate'], 'vs_past': e.get('vs_past', {}).get('win_rate'),
                                'vs_random': e['vs_random']['win_rate']} for e in evals[-8:]],
               'vs_teacher': {name[os.path.basename(m)]: r['teacher:2:8']['win_rate'] for m, r in ev['models'].items()},
               'vs_teacher_by_class': {name[os.path.basename(m)]: r['teacher:2:8']['by_class'] for m, r in ev['models'].items()}}
    path = f"{SWB}/results/stage3_{RUN}_{STAMP}.json"
    json.dump({'summary': summary, 'eval': ev, 'evals': evals}, open(path, 'w'), indent=2, ensure_ascii=False)
    print(path); print(json.dumps(summary, indent=1, ensure_ascii=False))
    vt = summary['vs_teacher']
    text = (f"更新 {summary['updates']:,} 回・通算 {summary['games'] / 1e6:.2f}M 局｜Drive に保存\\n"
            + (f"探索 Bot に: PPO {vt.get('ppo_latest', float('nan')):.1%}・BC {vt.get('bc', float('nan')):.1%}\\n" if vt else '')
            + status_text())
    write_status('完了', text)
    notify(f'{RUN} 完了（Colab）', text, ['white_check_mark'])
except Exception as e:
    notify(f'{RUN} まとめで失敗（Colab）', f'{type(e).__name__}: {e}\\n' + status_text(), ['warning'])
    raise
finally:
    if AUTO_DISCONNECT:
        from google.colab import runtime
        drive.flush_and_unmount()
        print('ランタイムを切ります（結果は Drive に保存済み）')
        runtime.unassign()
"""),
]

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
out = HERE / "stage3_colab.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(out)
