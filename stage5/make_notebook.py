"""stage5_colab.ipynb を作る。スクリプト本体は埋め込むので、スクリプトを直したらこれを実行し直す。

    python -B stage5/make_notebook.py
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


notify_cell = NOTIFY_CELL.replace("BC に", "全結合に")

cells = [
    md("""
# 段階5：Transformer 版の PPO 自己対戦

**A100 GPU ランタイム**（L4 でも可）を選び、下の「設定」を必要なら変えてから「ランタイム → すべてのセルを実行」を押すだけです。

- **全クラス対全クラス**：両方の席に、段階3の 21 デッキ＋ランクマで実際に当たった相手のデッキ（7 クラスを同じ割合）を配ります。自分の席の `MY_DECK_FRAC`（既定 20%）はナイトメア。強さは段階3と同じく「ナイトメア対 21 デッキ」で測ります。
- 方策のネットを、段階3の全結合（2048/1024）から **Transformer**（手札・盤面・墓地などを 1 つずつのトークンにして見比べる形）に替えて、段階3と同じ PPO 自己対戦を回します。
- はじめの `DISTILL_UPDATES` 回（既定 300 回、A100 で 1 時間前後の見込み）は、段階3の全結合 PPO（Drive の `ppo/nm_v1/policy_latest.pt`）の手と形勢判断を写します。そのあと PPO に切り替わります。`DISTILL_UPDATES = 0` にするとゼロから PPO だけで学びます。
- `TRAIN_MINUTES` 分たったら保存して止まり、探索 Bot（2/8）との対戦で **Transformer と全結合を同じ対局で**比べ、ランタイムを自動で切ります。
- すべて Drive の `MyDrive/swb/tf/<RUN>/` に保存されます。**切れても「すべてのセルを実行」をもう一度押せば続きから**学習します。段階3（`ppo/`）や段階4（`exit/`）のフォルダには触りません。
- 進み具合は ntfy でスマホに届きます（段階3と同じ宛先）。Drive の `tf/logs/` のログでも見られます。

**見るところ**：50 更新ごとの行の「局/秒」と「対局 ○ 秒・学習 ○ 秒」（学習のほうが長ければ GPU が律速）、写しの間は「一致」（全結合と同じ手を選ぶ割合）、200 更新ごとの「定点評価」の **全結合に ○ %**（50% を超えれば全結合より強い）。

**注意**：Colab はタブを閉じたり PC がスリープしたりすると止まります。タブを開いたまま出かけてください。
"""),
    code("""
# 設定（必要なら変えてから「すべてのセルを実行」）
import time; T0 = time.time()
RUN = 'tf_v1'            # 学習の名前。同じ名前なら前回の続きから。設定を大きく変えるときは名前を変える（別フォルダに保存）
MY_DECK = 'Nightmare-Champ'  # 仕上げたいデッキ。定点評価と最後の探索 Bot 戦はこのデッキで測る（段階3と同じ条件）
MY_DECK_FRAC = 0.2       # 学習で自分の席にこのデッキを配る割合。残りは全クラスのデッキから（全クラス対全クラス）。1.0 = 段階3と同じく固定
REFRESH_DECKS = True     # 始めに SV AiRENA から「ランクマで当たった相手」のデッキを取り直す（失敗したら埋め込みの一覧を使う）
MY_AGENTS = 'swbai'      # ランクマの相手を集める自分のエージェント（名前の頭か agentId、カンマ区切り）
TRAIN_MINUTES = 480      # 今回の学習時間（8 時間）。過ぎたら保存して評価に進む。同じ RUN で実行し直すと続きから
ENVS = 8192              # 同時対戦数（段階3と同じ）
LEARN = 'both'           # 'both' = 両方の席を学習 / 'mine' = 自分のデッキだけ（特化）
DISTILL_FROM = ''        # 写す元。空なら Drive の ppo/nm_v1/policy_latest.pt（無ければ ppo/ の一番新しい全結合）
DISTILL_UPDATES = 300    # 写しの更新回数（約 7,800 万局面）。0 = ゼロから PPO
D_MODEL, LAYERS = 256, 4 # Transformer の幅と層の数（約 630 万パラメータ、全結合の 590 万とほぼ同じ）。新しい RUN のときだけ効く
EVAL_PAIRS = 105         # 最後の評価の対局数（先後入れ替えで 2 倍の 210 局、21 デッキに 5 ペアずつ）
AUTO_DISCONNECT = True   # 全部終わったらランタイムを切る（結果は Drive に保存済み）
NTFY_TOPIC = '__NTFY__'  # スマホ通知の宛先（ntfy アプリでこの名前を購読）。'' で通知なし
NOTIFY_MINUTES = 60      # 途中経過を通知する間隔（分）
""".replace("__NTFY__", NTFY_TOPIC)),
    code("""
# 1. マシンの確認（対局は CPU、Transformer の推論と学習は GPU。A100 / L4 なら 12 コア）
import os, subprocess, sys
!nproc; free -g | head -2
!nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo "GPU なし（CPU ランタイム）"
if os.cpu_count() < 8:
    raise SystemExit(f'CPU が {os.cpu_count()} コアしかありません。「ランタイム → ランタイムのタイプを変更」で A100 か L4 を選び直してください')
try:
    GPU_GB = int(subprocess.run(['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split()[0]) / 1024
except Exception:
    raise SystemExit('GPU がありません。「ランタイム → ランタイムのタイプを変更」で A100 か L4 を選んでください')
MICRO_BATCH = 4096 if GPU_GB >= 70 else 2048 if GPU_GB >= 35 else 1024  # 学習で 1 度に GPU に載せる局面数（足りなければ自動で半分にする）
print(f'GPU {GPU_GB:.0f} GB → 1 回 {MICRO_BATCH:,} 局面ずつ学習')
"""),
    code("""
# 2. Google Drive をつなぐ
from google.colab import drive
drive.mount('/content/drive')
import os, glob, time
SWB = '/content/drive/MyDrive/swb'
RUN_DIR, LOGS = f'{SWB}/tf/{RUN}', f'{SWB}/tf/logs'
for d in (f'{SWB}/wheels', f'{SWB}/results', RUN_DIR, LOGS):
    os.makedirs(d, exist_ok=True)
STAMP = time.strftime('%Y%m%d_%H%M')
STATUS_FILE, SRC = f'{LOGS}/{RUN}_status.txt', '/content'
"""),
    code("# 2b. " + notify_cell.strip("\n")),
    code("""
# 3. swb-core を固定コミットで取得（2.1.0-rc.3、段階0〜4と同じ）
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
# 5. 写す元（段階3の全結合 PPO）を決める
import torch
resume = os.path.exists(f'{RUN_DIR}/last.pt')
if not DISTILL_FROM:
    cand = f'{SWB}/ppo/nm_v1/policy_latest.pt'
    if os.path.exists(cand):
        DISTILL_FROM = cand
    else:
        cands = [p for p in sorted(glob.glob(f'{SWB}/ppo/*/policy_latest.pt'), key=os.path.getmtime)
                 if torch.load(p, map_location='cpu', weights_only=False).get('arch') != 'tf']
        DISTILL_FROM = cands[-1] if cands else ''
if resume:
    print('続きから再開します:', RUN_DIR)
elif DISTILL_UPDATES and not DISTILL_FROM:
    raise SystemExit('写す元の全結合 PPO（ppo/<RUN>/policy_latest.pt）が見つかりません。DISTILL_FROM に置き場所を書くか、DISTILL_UPDATES = 0 にしてください')
else:
    print('写す元（定点評価の基準も）:', DISTILL_FROM or '（なし。ゼロから）')
"""),
    md("## スクリプト（実行するとファイルに書き出されるだけです）"),
    code("%%writefile /content/opponent_decks.json\n" + (ROOT / "data" / "opponent_decks.json").read_text(encoding="utf-8")),
    code("%%writefile /content/train_decks.json\n" + (ROOT / "data" / "train_decks.json").read_text(encoding="utf-8")),
    code("%%writefile /content/cards.json\n" + (ROOT / "data" / "cards.json").read_text(encoding="utf-8")),
    embed(HERE / "make_ranked_decks.py"),
    embed(ROOT / "stage2" / "train_bc.py"),
    embed(ROOT / "stage6" / "plus.py"),
    embed(ROOT / "stage3" / "train_ppo.py"),
    embed(ROOT / "stage3" / "eval_ppo.py"),
    embed(HERE / "tfnet.py"),
    embed(HERE / "train_ppo_tf.py"),
    code("""
# 学習に使うデッキ（ランクマで当たった相手を取り直す。失敗しても埋め込みの一覧で進む）
if REFRESH_DECKS:
    rc = subprocess.run([sys.executable, '-B', 'make_ranked_decks.py', '--agents', MY_AGENTS, '--base', 'opponent_decks.json',
                         '--cards', 'cards.json', '--out', 'train_decks_new.json'], cwd='/content').returncode
    if rc == 0:
        os.replace('/content/train_decks_new.json', '/content/train_decks.json')
    else:
        print('取り直せなかったので、埋め込みの一覧を使います')
import shutil; shutil.copyfile('/content/train_decks.json', f'{RUN_DIR}/train_decks_{STAMP}.json')
"""),
    md("## A. 学習（写し → PPO、`TRAIN_MINUTES` 分）"),
    code(RUN_LOGGED.strip("\n") + """

import sys
start_upd = torch.load(f'{RUN_DIR}/last.pt', map_location='cpu', weights_only=False)['update'] if resume else 0
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'GPU なし'
notify(f'{RUN} 開始（Colab・Transformer）', f"{'続きから（更新 ' + format(start_upd, ',') + ' 回）' if resume else '最初から'}｜学習 {hm(TRAIN_MINUTES * 60)}｜"
       f"CPU {os.cpu_count()} コア・{gpu}｜同時対戦 {ENVS:,}", ['rocket'])
cmd = [sys.executable, '-B', 'train_ppo_tf.py', '--core', '/content/swb-core', '--ckpt', RUN_DIR,
       '--decks', '/content/train_decks.json', '--eval-decks', '/content/opponent_decks.json', '--my-deck', MY_DECK,
       '--my-deck-frac', str(MY_DECK_FRAC), '--envs', str(ENVS), '--learn', LEARN,
       '--distill-updates', str(DISTILL_UPDATES), '--d-model', str(D_MODEL), '--layers', str(LAYERS),
       '--micro-batch', str(MICRO_BATCH), '--max-minutes', str(TRAIN_MINUTES), '--log-every', '50']
if DISTILL_FROM:
    cmd += ['--distill-from', DISTILL_FROM]
with Reporter(time.time() + TRAIN_MINUTES * 60):
    train_rc = run_logged(cmd, f'{LOGS}/{RUN}_train_{STAMP}.log')
if train_rc != 0:   # 止めずに評価・保存・切断へ進む（ランタイムを残さないため）
    write_status('学習が失敗', status_text())
    notify(f'{RUN} 学習が止まりました（Colab）', f'終了コード {train_rc}。ログ: tf/logs/{RUN}_train_{STAMP}.log\\n' + status_text(), ['warning'])
"""),
    md("## B. 評価（探索 Bot 2/8 に、21 デッキ・先後入れ替え。Transformer の最新・最高と全結合を同じ対局で比べる）"),
    code("""
models = ','.join(f'{RUN_DIR}/{m}' for m in ('policy_latest.pt', 'policy_best.pt', 'anchor.pt') if os.path.exists(f'{RUN_DIR}/{m}'))
!cd /content && python -B eval_ppo.py --core /content/swb-core --model {models} --my-deck {MY_DECK} --decks /content/opponent_decks.json --pairs {EVAL_PAIRS} --opponents teacher:2:8 --out /content/eval.json 2>&1 | tee -a {LOGS}/{RUN}_eval_{STAMP}.log
"""),
    code("""
# 結果をまとめて Drive に保存し、表示（この出力を貼って返してください）。そのあとランタイムを切る
import json
try:
    hist = [json.loads(l) for l in open(f'{RUN_DIR}/history.jsonl')]
    evals = [json.loads(l) for l in open(f'{RUN_DIR}/eval.jsonl')] if os.path.exists(f'{RUN_DIR}/eval.jsonl') else []
    ev = json.load(open('/content/eval.json')) if os.path.exists('/content/eval.json') else {'models': {}}
    name = {'policy_latest.pt': 'tf_latest', 'policy_best.pt': 'tf_best', 'anchor.pt': 'mlp'}
    h = hist[-1]
    summary = {'run': RUN, 'updates': h['update'], 'phase': h.get('phase'), 'games': h['games'], 'samples': h['samples'],
               'speed': {k: h[k] for k in ('rollout_s', 'update_s')},
               'last': {k: round(h[k], 4) for k in ('ent', 'kl', 'clipfrac', 'explained_var', 'distill_acc')},
               'checkpoints': [{'update': e['update'], 'vs_mlp': e['vs_bc']['win_rate'], 'vs_past': e.get('vs_past', {}).get('win_rate'),
                                'vs_random': e['vs_random']['win_rate']} for e in evals[-8:]],
               'vs_teacher': {name[os.path.basename(m)]: r['teacher:2:8']['win_rate'] for m, r in ev['models'].items()},
               'vs_teacher_by_class': {name[os.path.basename(m)]: r['teacher:2:8']['by_class'] for m, r in ev['models'].items()}}
    path = f"{SWB}/results/stage5_{RUN}_{STAMP}.json"
    json.dump({'summary': summary, 'eval': ev, 'evals': evals}, open(path, 'w'), indent=2, ensure_ascii=False)
    print(path); print(json.dumps(summary, indent=1, ensure_ascii=False))
    vt = summary['vs_teacher']
    text = (f"更新 {summary['updates']:,} 回・通算 {summary['games'] / 1e6:.2f}M 局｜Drive に保存\\n"
            + (f"探索 Bot に: Transformer {vt.get('tf_latest', float('nan')):.1%}（最高 {vt.get('tf_best', float('nan')):.1%}）・全結合 {vt.get('mlp', float('nan')):.1%}\\n" if vt else '')
            + status_text())
    write_status('完了', text)
    notify(f'{RUN} 完了（Colab・Transformer）', text, ['white_check_mark'])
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

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "A100"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = HERE / "stage5_colab.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(out)
