"""stage6_colab.ipynb を作る。スクリプト本体は埋め込むので、スクリプトを直したらこれを実行し直す。

    python -B stage6/make_notebook.py
"""
import json
import sys
from pathlib import Path

# --focus: 苦手クラス（レート上位のナイトメア・ビショップ）に寄せた追加学習用（stage6_focus_colab.ipynb）
FOCUS = "--focus" in sys.argv

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "stage3"))
from notebook_common import NOTIFY_CELL  # noqa: E402

NTFY_TOPIC = "swb-ppo-p2yfusaf62cz"  # 段階3〜5と同じ宛先


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


def embed(path: Path, name: str | None = None):
    return code(f"%%writefile /content/{name or path.name}\n" + path.read_text(encoding="utf-8"))


cells = [
    md("""
# 段階6：全結合 PPO（Kaggle 流の部品つき）。Transformer も同時に回せる

**A100 GPU ランタイム**を選び（L4 でも動きますが、Transformer の進みが A100 の 1/3 ほどなので、自動で軽くします）、下の「設定」を必要なら変えてから「ランタイム → すべてのセルを実行」を押すだけです。

**既定は全結合だけ**です（L4 で十分）。`RUN_TF = True` にすると、同じランタイムで Transformer も同時に走らせます（A100 がおすすめ）。

| | 全結合（`FC_RUN`） | Transformer（`TF_RUN`） |
| --- | --- | --- |
| 始める場所 | 段階3の PPO（`ppo/nm_v1/policy_latest.pt` = u48007 系）の続き | 段階5の続き（あれば）か、全結合を写してから |
| 席 | 自分はナイトメア固定、相手は SV AiRENA のランキング全体＋ランクマの相手（約 250 デッキ・約 310 種類のカード） | 全クラス対全クラス（自分の席の 20% はナイトメア） |
| 保存先 | Drive `swb/ppo/<FC_RUN>/` | Drive `swb/tf/<TF_RUN>/` |

**どちらにも、今回の調査で入れた部品**（`plus.py`）が入ります。

- **隠れた情報を見る価値ネット**：学習のときだけ、相手の手札・デッキ・次ターンの疾走打点（swb-core の `oracle_v4`）を見て形勢を判断し、それで手の良し悪しを測ります（PerfectDou の方法）。
- **公開の価値ヘッドへの蒸留**：ランクマの Bot は探索の葉の評価にモデルの価値出力を使います。その価値ヘッドを、実際の勝敗と上の価値ネットの答えを混ぜた目標で学ばせます。ONNX の形は今までと同じです。
- **脅威の予測**：相手の次ターンの疾走打点・出せる枚数を当てる補助の出力。手札を抱えたまま大打点で落とされる負け方への対策です。
- **UPGO**（Kaggle Lux AI の上位）・**PFSP**（勝ちにくい過去の自分を多めに相手にする）・**ナイトメアの相手とエルフの相手を 2 倍**（ランクマでナイトメアのミラーが 4 勝 11 敗、エルフが 9 勝 10 敗）。

**CPU と GPU の分け方**：対局のシミュレーションは両方とも CPU で、同じコアを分け合います（手元の 4 コアで、全結合の速さは単独の 88%）。
ネットの計算は既定で両方 GPU です（全結合は小さいので GPU の数 % しか使いません）。`FC_DEVICE = 'cpu'` にすると全結合のネットも CPU で計算しますが、対局と CPU を取り合うので遅くなります。

`TRAIN_MINUTES` 分たったら両方保存して止まり、最後に探索 Bot（2/8）と、**モデル単体**と**探索＋モデルの価値**（ランクマと同じ打ち方）の両方で、
新しい 2 つと u48007 を比べてから、ランタイムを自動で切ります。切れても「すべてのセルを実行」をもう一度押せば両方とも続きから学習します。

**見るところ**：各ログの「価値の説明率 ○（公開 ○）」。1 つ目が隠れた情報を見る価値ネット、（公開）が ONNX に出る価値ヘッドで、どちらも上がっていけば順調です。
始めの `CRITIC_WARMUP` 更新は価値ネットだけを学び、方策は動きません。

**注意**：Colab はタブを閉じたり PC がスリープしたりすると止まります。タブを開いたまま出かけてください。
"""),
    code("""
# 設定（必要なら変えてから「すべてのセルを実行」）
import time; T0 = time.time()
FC_RUN = 'fc_plus_v1'     # 全結合の学習の名前（Drive の ppo/ の下）。同じ名前なら続きから
TF_RUN = 'tf_plus_v1'     # Transformer の学習の名前（Drive の tf/ の下）
RUN_FC, RUN_TF = True, False  # 全結合だけ（既定）。Transformer も一緒に回すなら RUN_TF = True（A100 がおすすめ）
FC_INIT = ''              # 全結合の始める場所。空なら Drive の ppo/nm_v1/policy_latest.pt（.onnx も可。例 '/content/drive/MyDrive/swb/models/ppo_u48007.onnx'）
TF_INIT = ''              # Transformer を段階5の続きから始めるなら policy_latest.pt。空なら tf/tf_v1/policy_latest.pt があればそれ、無ければ全結合を写してから
DISTILL_UPDATES = 0       # Transformer を全結合から写すときの更新回数（TF_INIT があるときは使わない）。0 = 自動（A100 は 300、L4 は 150）
TRAIN_MINUTES = 480       # 今回の学習時間（8 時間）。過ぎたら保存して評価に進む
FC_ENVS, TF_ENVS = 0, 0       # 同時対戦数。0 = 自動（全結合だけなら 8,192、2 つ回すときは 4,096。Transformer は A100 で 4,096、L4 で 2,048）
FC_DEVICE = 'cuda'        # 全結合のネットの計算場所。'cpu' にもできるが遅い（上の説明）
MY_DECK = 'Nightmare-Champ'
CLASS_BOOST = '5:2,1:2,6:1.5'  # 相手デッキのクラスの重み（5 ナイトメア・1 エルフ 2 倍、6 ビショップ 1.5 倍。ランクマで負け越し）。'' で無し
FOCUS_CLASSES = ''        # 寄せるクラス（例 '5,6' = ナイトメアとビショップ）。そのクラスはレート上位 FOCUS_TOP 個だけ残し、相手の FOCUS_SHARE をそのクラスにする（CLASS_BOOST は自動で置き換え）
FOCUS_TOP, FOCUS_SHARE = 15, 0.6
PLUS = dict(oracle_critic=1, value_distill=0.5, critic_warmup=30, threat_aux=0.1, upgo=0.5, pfsp=2.0)  # 今回の部品。0 で切れる
REFRESH_DECKS = True      # 始めに SV AiRENA からデッキを取り直す（ランキングに載っている全エージェント＋ランクマで当たった相手）
MY_AGENTS = 'swbai'
EVAL_PAIRS = 63           # 最後の評価（モデル単体）の対局数（先後入れ替えで 2 倍、21 デッキに 3 ペアずつ）
SEARCH_PAIRS = 42         # 最後の評価（探索＋価値）の対局数（同じく 2 倍）
AUTO_DISCONNECT = True
NTFY_TOPIC = '__NTFY__'
NOTIFY_MINUTES = 60
""".replace("__NTFY__", NTFY_TOPIC)),
    code("""
# 1. マシンの確認
import os, subprocess, sys
!nproc; free -g | head -2
!nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo "GPU なし"
if os.cpu_count() < 8:
    raise SystemExit(f'CPU が {os.cpu_count()} コアしかありません。「ランタイム → ランタイムのタイプを変更」で A100 か L4 を選び直してください')
try:
    GPU_GB = int(subprocess.run(['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split()[0]) / 1024
except Exception:
    raise SystemExit('GPU がありません。「ランタイム → ランタイムのタイプを変更」で A100 か L4 を選んでください')
MICRO_BATCH = 2048 if GPU_GB >= 70 else 1024  # 全結合と GPU を分け合う（足りなければ自動で半分にする）
FAST_GPU = GPU_GB >= 35   # A100。L4（24 GB）は Transformer の計算が A100 の 1/3 ほどなので、Transformer を軽くする
TF_ENVS = TF_ENVS or (4096 if FAST_GPU else 2048)
FC_ENVS = FC_ENVS or (4096 if RUN_TF else 8192)
DISTILL_UPDATES = DISTILL_UPDATES or (300 if FAST_GPU else 150)
print(f'GPU {GPU_GB:.0f} GB → Transformer は同時対戦 {TF_ENVS:,}・1 回 {MICRO_BATCH:,} 局面ずつ学習・写し {DISTILL_UPDATES} 更新')
if not FAST_GPU and RUN_TF:
    print('L4 では Transformer の 1 更新に 1 分ほどかかる見込みです。Transformer を本格的に回すなら A100 がおすすめです')
"""),
    code("""
# 2. Google Drive をつなぐ
from google.colab import drive
drive.mount('/content/drive')
import glob
SWB = '/content/drive/MyDrive/swb'
FC_DIR, TF_DIR, LOGS = f'{SWB}/ppo/{FC_RUN}', f'{SWB}/tf/{TF_RUN}', f'{SWB}/stage6/logs'
for d in (f'{SWB}/wheels', f'{SWB}/results', FC_DIR, TF_DIR, LOGS):
    os.makedirs(d, exist_ok=True)
STAMP = time.strftime('%Y%m%d_%H%M')
RUN = f'{FC_RUN}+{TF_RUN}'
RUN_DIR = FC_DIR   # 通知のセルが使う（下で 2 つ分の状態を自前でまとめる）
STATUS_FILE, SRC = f'{LOGS}/status.txt', '/content'
"""),
    code("# 2b. " + NOTIFY_CELL.strip("\n")),
    code("""
# 3. swb-core を固定コミットで取得（2.1.0-rc.3、段階0〜5と同じ）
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
# 5. 始める場所を決める
import torch
def load(p):
    return torch.load(p, map_location='cpu', weights_only=False)

def onnx_to_pt(src, dst):   # 段階3の ONNX（BCNet）から重みを戻す
    import onnx, onnx.numpy_helper as nh
    w = {i.name: torch.from_numpy(nh.to_array(i).copy()) for i in onnx.load(str(src)).graph.initializer}
    upd = int(''.join(c for c in os.path.basename(src) if c.isdigit()) or 0)
    torch.save({'model': {k: w[k] for k in ('body.0.weight', 'body.0.bias', 'body.2.weight', 'body.2.bias', 'policy.weight', 'policy.bias', 'value.weight', 'value.bias')},
                'args': {'hidden': w['body.0.weight'].shape[0], 'hidden2': w['body.2.weight'].shape[0]}, 'update': upd, 'source': str(src)}, dst)

fc_resume, tf_resume = os.path.exists(f'{FC_DIR}/last.pt'), os.path.exists(f'{TF_DIR}/last.pt')
if not FC_INIT:
    FC_INIT = f'{SWB}/ppo/nm_v1/policy_latest.pt'
if FC_INIT.endswith('.onnx'):
    onnx_to_pt(FC_INIT, '/content/fc_init.pt'); print('ONNX から重みを戻しました:', FC_INIT); FC_INIT = '/content/fc_init.pt'
if not os.path.exists(FC_INIT) and not (fc_resume and (tf_resume or TF_INIT)):
    raise SystemExit(f'全結合の始める場所 {FC_INIT} がありません。FC_INIT に policy_latest.pt か ppo_u48007.onnx の置き場所を書いてください')
if os.path.exists(FC_INIT):
    print(f"全結合の始める場所: {FC_INIT}（更新 {load(FC_INIT).get('update', 0):,} 回）")
if not TF_INIT and os.path.exists(f'{SWB}/tf/tf_v1/policy_latest.pt'):
    TF_INIT = f'{SWB}/tf/tf_v1/policy_latest.pt'
print('全結合:', '続きから ' + FC_DIR if fc_resume else '新しく ' + FC_DIR)
print('Transformer:', '続きから ' + TF_DIR if tf_resume else ('段階5の続き ' + TF_INIT if TF_INIT else f'全結合を {DISTILL_UPDATES} 更新写してから'))
"""),
    md("## スクリプト（実行するとファイルに書き出されるだけです）"),
    code("%%writefile /content/opponent_decks.json\n" + (ROOT / "data" / "opponent_decks.json").read_text(encoding="utf-8")),
    code("%%writefile /content/train_decks.json\n" + (ROOT / "data" / "train_decks_all.json").read_text(encoding="utf-8")),
    code("%%writefile /content/cards.json\n" + (ROOT / "data" / "cards.json").read_text(encoding="utf-8")),
    embed(ROOT / "stage5" / "make_ranked_decks.py"),
    embed(HERE / "make_focus_decks.py"),
    embed(ROOT / "stage2" / "train_bc.py"),
    embed(HERE / "plus.py"),
    embed(ROOT / "stage3" / "train_ppo.py"),
    embed(ROOT / "stage3" / "eval_ppo.py"),
    embed(ROOT / "stage5" / "tfnet.py"),
    embed(ROOT / "stage5" / "train_ppo_tf.py"),
    embed(ROOT / "stage4" / "exit_common.py"),
    embed(ROOT / "stage4" / "eval_exit.py"),
    code("""
# 学習に使うデッキ（ランクマで当たった相手を取り直す。失敗しても埋め込みの一覧で進む）
import json
if REFRESH_DECKS:
    rc = subprocess.run([sys.executable, '-B', 'make_ranked_decks.py', '--agents', MY_AGENTS, '--base', 'opponent_decks.json',
                         '--cards', 'cards.json', '--leaderboard-top', '5000', '--out', 'train_decks_new.json'], cwd='/content').returncode
    if rc == 0:
        os.replace('/content/train_decks_new.json', '/content/train_decks.json')
    else:
        print('取り直せなかったので、埋め込みの一覧を使います')
if FOCUS_CLASSES:   # 苦手クラスの上位デッキに寄せる
    r = subprocess.run([sys.executable, '-B', 'make_focus_decks.py', '--decks', 'train_decks.json', '--cards', 'cards.json', '--classes', FOCUS_CLASSES,
                        '--top', str(FOCUS_TOP), '--share', str(FOCUS_SHARE), '--my-deck', MY_DECK, '--out', 'train_decks_focus.json',
                        '--eval-out', 'focus_eval_decks.json'], cwd='/content')
    if r.returncode != 0:
        raise SystemExit('寄せたデッキ一覧を作れませんでした（上のエラーを見てください）')
    os.replace('/content/train_decks_focus.json', '/content/train_decks.json')
    CLASS_BOOST = json.load(open('/content/train_decks.json'))['class_boost']
    print('CLASS_BOOST を置き換えました:', CLASS_BOOST)
import shutil; shutil.copyfile('/content/train_decks.json', f'{LOGS}/train_decks_{STAMP}.json')
"""),
    md("## A. 学習（2 つを同時に、`TRAIN_MINUTES` 分）"),
    code("""
import threading
plus_args = []
for k, v in PLUS.items():
    plus_args += ['--' + k.replace('_', '-'), str(v)]
if CLASS_BOOST:
    plus_args += ['--class-boost', CLASS_BOOST]
common = ['--core', '/content/swb-core', '--my-deck', MY_DECK, '--max-minutes', str(TRAIN_MINUTES),
          '--torch-threads', '2'] + plus_args
fc_cmd = [sys.executable, '-B', 'train_ppo.py', '--ckpt', FC_DIR, '--decks', '/content/train_decks.json', '--deck-weighting', 'uniform',
          '--envs', str(FC_ENVS), '--device', FC_DEVICE, '--log-every', '50'] + common + (['--init', FC_INIT] if os.path.exists(FC_INIT) else [])
tf_cmd = [sys.executable, '-B', 'train_ppo_tf.py', '--ckpt', TF_DIR, '--decks', '/content/train_decks.json', '--eval-decks', '/content/opponent_decks.json',
          '--envs', str(TF_ENVS), '--micro-batch', str(MICRO_BATCH), '--log-every', '5'] + common  # Transformer は 1 更新が長いので 5 更新ごとに表示
if TF_INIT:
    tf_cmd += ['--init', TF_INIT, '--anchor', FC_INIT if os.path.exists(FC_INIT) else TF_INIT, '--distill-updates', '0']
else:
    tf_cmd += ['--distill-from', FC_INIT, '--distill-updates', str(DISTILL_UPDATES)]

def run_bg(cmd, log, tag, out):
    print('$', ' '.join(cmd), flush=True)
    with open(log, 'a') as lf, subprocess.Popen(cmd, cwd=SRC, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                                env=dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')) as p:
        for line in p.stdout:
            if 'Warning' in line or 'warn(' in line or 'kaiming' in line:
                continue
            print(f'[{tag}] ' + line, end='', flush=True); lf.write(line); lf.flush()
    out[tag] = p.returncode

def run_status(d, name):
    h = read_jsonl(f'{d}/history.jsonl', last=200)
    e = read_jsonl(f'{d}/eval.jsonl', last=1)
    if not h:
        return f'{name}: まだ記録なし'
    x = h[-1]
    s = f"{name}: 更新 {x['update']:,}・{x['games'] / 1e6:.2f}M 局・価値の説明率 {x['explained_var']:.2f}（公開 {x.get('explained_var_public', float('nan')):.2f}）"
    if e:
        s += f"・定点評価 基準に {e[-1]['vs_bc']['win_rate']:.0%}"
    return s

def status_text(train_start=None, deadline=None):   # 通知のセルの関数を 2 つ分に差し替える
    lines = [f'経過 {hm(time.time() - T0)}' + (f'・学習の残り {hm(deadline - time.time())}' if deadline else '')]
    if RUN_FC: lines.append(run_status(FC_DIR, '全結合'))
    if RUN_TF: lines.append(run_status(TF_DIR, 'Transformer'))
    return '\\n'.join(lines)

gpu = torch.cuda.get_device_name(0)
notify(f'段階6 開始（Colab）', f"全結合 {'続きから' if fc_resume else '新しく'}・Transformer {'続きから' if tf_resume else '新しく'}｜学習 {hm(TRAIN_MINUTES * 60)}｜"
       f"CPU {os.cpu_count()} コア・{gpu}", ['rocket'])
rcs, threads = {}, []
if RUN_FC:
    threads.append(threading.Thread(target=run_bg, args=(fc_cmd, f'{LOGS}/{FC_RUN}_train_{STAMP}.log', '全結合', rcs)))
if RUN_TF:
    threads.append(threading.Thread(target=run_bg, args=(tf_cmd, f'{LOGS}/{TF_RUN}_train_{STAMP}.log', 'TF', rcs)))
with Reporter(time.time() + TRAIN_MINUTES * 60):
    for t in threads:
        t.start(); time.sleep(30)   # 2 つ目は少し遅らせて起動（GPU のメモリ確保が重ならないように）
    for t in threads:
        t.join()
bad = {k: v for k, v in rcs.items() if v != 0}
if bad:   # 止めずに評価・保存・切断へ進む
    write_status('学習が失敗', status_text())
    notify('段階6 学習が止まりました（Colab）', f'終了コード {bad}。ログ: stage6/logs/\\n' + status_text(), ['warning'])
"""),
    md("## B. 評価（探索 Bot 2/8 に、ナイトメア対 21 デッキ・先後入れ替え。新しい 2 つと始めたときの全結合を比べる）"),
    code("""
cands = {'fc': f'{FC_DIR}/policy_latest.pt' if RUN_FC else '', 'tf': f'{TF_DIR}/policy_latest.pt' if RUN_TF else '',
         'start': FC_INIT if os.path.exists(FC_INIT) else f'{FC_DIR}/anchor.pt'}
cands = {k: v for k, v in cands.items() if v and os.path.exists(v)}
models = ','.join(cands.values())
# 1) モデル単体
!cd /content && python -B eval_ppo.py --core /content/swb-core --model {models} --my-deck {MY_DECK} --decks /content/opponent_decks.json --pairs {EVAL_PAIRS} --opponents teacher:2:8 --out /content/eval.json 2>&1 | grep -v Warn | tee -a {LOGS}/eval_{STAMP}.log
# 2) 探索＋モデルの価値（ランクマの Bot と同じ打ち方）対 探索だけ
for k, p in cands.items():
    !cd /content && python -B eval_exit.py --core /content/swb-core --a {p} --b teacher --my-deck {MY_DECK} --decks /content/opponent_decks.json --pairs {SEARCH_PAIRS} --out /content/search_{k}.json 2>&1 | grep -v -i warn | tee -a {LOGS}/eval_{STAMP}.log
# 3) 寄せたときは、寄せたクラスの上位デッキだけを相手に、新しいモデルと始めたモデルを直接対戦（探索つき）
if FOCUS_CLASSES and 'fc' in cands and 'start' in cands:
    fp, fa, fb = 2 * FOCUS_TOP * len(FOCUS_CLASSES.split(',')), cands['fc'], cands['start']
    !cd /content && python -B eval_exit.py --core /content/swb-core --a {fa} --b {fb} --my-deck {MY_DECK} --decks /content/focus_eval_decks.json --pairs {fp} --out /content/focus_h2h.json 2>&1 | grep -v -i warn | tee -a {LOGS}/eval_{STAMP}.log
"""),
    code("""
# 結果をまとめて Drive に保存し、表示（この出力を貼って返してください）。ランクマ用の ONNX も results/ に写す。そのあとランタイムを切る
import json
try:
    ev = json.load(open('/content/eval.json')) if os.path.exists('/content/eval.json') else {'models': {}}
    inv = {v: k for k, v in cands.items()}
    summary = {'stamp': STAMP, 'runs': {}}
    for name, d in (('fc', FC_DIR), ('tf', TF_DIR)):
        h = read_jsonl(f'{d}/history.jsonl', last=1)
        if h:
            h = h[-1]
            summary['runs'][name] = {'updates': h['update'], 'games': h['games'],
                                     **{k: round(h[k], 4) for k in ('ent', 'explained_var', 'explained_var_public', 'vf_oracle', 'threat', 'upgo') if k in h},
                                     'evals': [{'update': e['update'], 'vs_anchor': e['vs_bc']['win_rate']} for e in read_jsonl(f'{d}/eval.jsonl', last=4)]}
    summary['model_vs_teacher'] = {inv.get(m, m): r['teacher:2:8']['win_rate'] for m, r in ev['models'].items()}
    summary['search_plus_value_vs_teacher'] = {}
    for k in cands:
        p = f'/content/search_{k}.json'
        if os.path.exists(p):
            r = json.load(open(p))
            summary['search_plus_value_vs_teacher'][k] = r.get('win_rate', r)
    if os.path.exists('/content/focus_h2h.json'):
        r = json.load(open('/content/focus_h2h.json'))
        summary['focus_new_vs_start'] = {'win_rate': r['win_rate'], 'games': r['games'], 'by_class': r['by_class']}
    for name, d in (('fc', FC_DIR), ('tf', TF_DIR)):
        if os.path.exists(f'{d}/ppo_policy.onnx'):
            u = summary['runs'].get(name, {}).get('updates', 0)
            shutil.copyfile(f'{d}/ppo_policy.onnx', f'{SWB}/results/stage6_{name}_u{u}_{STAMP}.onnx')
    path = f'{SWB}/results/stage6_{STAMP}.json'
    json.dump({'summary': summary, 'eval': ev}, open(path, 'w'), indent=2, ensure_ascii=False)
    print(path); print(json.dumps(summary, indent=1, ensure_ascii=False))
    text = (f"単体 {json.dumps(summary['model_vs_teacher'], ensure_ascii=False)}\\n探索＋価値 {json.dumps(summary['search_plus_value_vs_teacher'], ensure_ascii=False)}\\n"
            + (f"寄せたクラスで新対始め {json.dumps(summary['focus_new_vs_start'], ensure_ascii=False)}\\n" if 'focus_new_vs_start' in summary else '')
            + status_text())
    write_status('完了', text)
    notify('段階6 完了（Colab）', text, ['white_check_mark'])
except Exception as e:
    notify('段階6 まとめで失敗（Colab）', f'{type(e).__name__}: {e}\\n' + status_text(), ['warning'])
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
if FOCUS:
    cfg = next(c for c in cells if c["cell_type"] == "code" and any("FC_RUN = " in x for x in c["source"]))
    src = "".join(cfg["source"])
    for a, b in (("FC_RUN = 'fc_plus_v1'", "FC_RUN = 'fc_focus_nmbi'"),
                 ("FC_INIT = ''", "FC_INIT = '/content/drive/MyDrive/swb/ppo/fc_plus_v1/policy_latest.pt'"),
                 ("TRAIN_MINUTES = 480", "TRAIN_MINUTES = 240"),
                 ("FOCUS_CLASSES = ''", "FOCUS_CLASSES = '5,6'")):
        assert a in src, a
        src = src.replace(a, b)
    cfg["source"] = src.splitlines(keepends=True)
    cells[0] = md("""
# 段階6（寄せ）：レート上位のナイトメアとビショップに寄せて追加学習

今日の全結合（`ppo/fc_plus_v1/policy_latest.pt`）から始め、相手の 6 割をランキング上位のナイトメア 15 個・ビショップ 15 個にして 4 時間学習します。
残りの 4 割はほかのクラスのまま当てるので、ほかのクラスへの強さを忘れにくくしています。保存先は Drive `swb/ppo/fc_focus_nmbi/` で、元の学習には触りません。

**L4 か A100 の GPU ランタイム**を選び、「ランタイム → すべてのセルを実行」を押すだけです。
最後に、寄せたクラスの上位デッキだけを相手に「新しいモデル対始めたモデル」を探索つきで直接対戦させ、結果を通知と Drive `swb/results/` に残します。50% を超えていれば、そのクラスに強くなっています。
""")
out = HERE / ("stage6_focus_colab.ipynb" if FOCUS else "stage6_colab.ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(out)
