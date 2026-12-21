"""stage6_kaggle.ipynb（段階6の全結合 PPO を Kaggle で回す版）と kaggle/kernel-metadata.json を作る。
段階3の Kaggle 版（stage3/make_kaggle_notebook.py）を元に、次を変えた:
- 段階6の部品（plus.py: 隠れた情報を見る価値ネット・脅威の予測・UPGO・PFSP・クラスの重み）を入れる。
- 相手デッキは SV AiRENA のランキング全体＋ランクマで当たった相手（data/train_decks_all.json、約 250 デッキ・約 310 種類のカード）。
- GPU が無くても回る（新しいアカウントは GPU が使えないため）。インターネットが無くても、入力に wheel・bundle.json・始める方策があれば回る。
- 始める方策に段階3の ONNX（ppo_u48007.onnx など）も使える。
- 最後に「探索＋モデルの価値」（ランクマの Bot と同じ打ち方）でも評価する。

    python -B stage6/make_kaggle_notebook.py [--ntfy-topic swb-ppo-xxxx] [--kaggle-user NAME]
    python -B stage6/make_kaggle_notebook.py --preset bishop   # 自分のデッキを上位ビショップ（きんちゃく）にした版 stage6_bishop_kaggle.ipynb

Colab 版（make_notebook.py）との違い:
- Drive の代わりに、チェックポイントは Kaggle Dataset（CKPT_DATASET）に置く。Kaggle Secret の KAGGLE_API_TOKEN があれば
  始めに最新版をダウンロードし、終わりに新しいバージョンとして上げるので、毎回「保存して実行」だけで続きから回る。
  トークンが無ければ、ノートブックに付けた入力（/kaggle/input）から探して始め、結果は /kaggle/working（バージョンの出力）に残す。
- セッション上限（GPU 12 時間、TPU 9 時間）から学習時間を自動で決める。同時対戦数は CPU コア数から決める（4 コアで 4,096）。
- 進み具合を ntfy.sh でスマホに通知する（NOTIFY_MINUTES ごと、開始・終了・失敗時）。
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "stage3"))
from notebook_common import NOTIFY_CELL, RUN_LOGGED  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ntfy-topic", default="swb-ppo-p2yfusaf62cz")
ap.add_argument("--kaggle-user", default="YOUR_KAGGLE_NAME")
ap.add_argument("--slug", default="")
ap.add_argument("--preset", choices=("nightmare", "bishop"), default="nightmare")
args = ap.parse_args()

# 版ごとの違い。bishop は自分の席を上位ビショップ「きんちゃく」（レート 2001・ランキング 12 位、ランクマの setup --deck bishop と同じ 40 枚）にして、
# いちばん新しい全結合（ppo_fcplus_u77352.onnx。ナイトメアで学習したもの）から始める。
PRESETS = {
    "nightmare": dict(run="fc_plus_v1", my_deck="Nightmare-Champ", deck_label="ナイトメア", init_glob="ppo_u*.onnx", init_name="ppo_u48007.onnx",
                      out="stage6_kaggle.ipynb", kdir="kaggle", slug="swb-ppo-plus", gpu=False),
    "bishop": dict(run="fc_bishop_v1", my_deck="きんちゃく", deck_label="ビショップ（きんちゃく・地害の兎型）", init_glob="ppo_*u*.onnx",
                   init_name="ppo_fcplus_u77352.onnx", out="stage6_bishop_kaggle.ipynb", kdir="kaggle_bishop", slug="swb-ppo-bishop", gpu=False),
}
P = PRESETS[args.preset]
if not args.slug:
    args.slug = P["slug"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {"trusted": True}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def embed(path: Path, name: str | None = None):
    return code(f"%%writefile /tmp/swb/{name or path.name}\n" + path.read_text(encoding="utf-8"))


SETTINGS = """
# 設定（必要なら変えてから「Save Version → Save & Run All」）
import time; T0 = time.time()  # セッション開始の目安（学習時間の自動計算に使う）
RUN = '__RUN__'           # 学習の名前。同じ名前なら続きから
MY_DECK = '__MY_DECK__'  # 自分のデッキ（opponent_decks.json の agent 名か nemesis）
INIT_ONNX = ''               # 始める方策の ONNX（空なら入力の中から __INIT_GLOB__ を探し、名前の数字（更新回数）がいちばん大きいもの。続きがあれば使わない）
CLASS_BOOST = '5:2,1:2,6:1.5'  # 相手デッキのクラスの重み（5 ナイトメア・1 エルフ 2 倍、6 ビショップ 1.5 倍。ランクマで負け越し）
PLUS = dict(oracle_critic=1, value_distill=0.5, critic_warmup=30, threat_aux=0.1, upgo=0.5, pfsp=2.0)  # 段階6の部品。0 で切れる
SEARCH_PAIRS = 21            # 最後の「探索＋価値」の評価の対局数（先後入れ替えで 2 倍）
CKPT_DATASET = ''            # チェックポイントを置く Kaggle Dataset（'ユーザー名/swb-ppo' の形）。Secret の KAGGLE_API_TOKEN があれば、始めに最新版を読み、終わりに新しいバージョンを上げる
TRAIN_MINUTES = 0            # 学習時間（分）。0 = セッション上限から自動（GPU 12 時間なら約 10 時間半）
ENVS = 0                     # 同時対戦数。0 = 自動（GPU ありは CPU コア数 × 1,024、GPU なしは 2,048）
LEARN = 'both'               # 'both' = 両方の席を学習（いろいろなデッキを覚える） / 'mine' = 自分のデッキだけ（特化）
BC_INIT = ''                 # ONNX も無いときに使う BC の best.pt（空なら入力から探す）
EVAL_PAIRS = 21              # 最後の評価の対局数（先後入れ替えで 2 倍、21 デッキに 1 ペアずつ）。4 コアで 10 分ほど
NTFY_TOPIC = '__NTFY__'  # スマホ通知の宛先（ntfy アプリでこの名前を購読）。'' で通知なし
NOTIFY_MINUTES = 60          # 途中経過を通知する間隔（分）
"""

BISHOP_INTRO = """
# 段階6：ビショップ使いの全結合 PPO（Kaggle 版）

自分のデッキを上位ビショップ「きんちゃく」（レート 2001・ランキング 12 位の「地害の兎」型、ランクマの `setup --deck bishop` と同じ 40 枚）にして、
いちばん新しい全結合（`ppo_fcplus_u77352.onnx`、ナイトメアで学習したもの）から追加で学習します。
今のモデルはビショップを持たせると「探索＋モデル」で 55% ほどで、ナイトメア（75〜78%）ほど評価が効いていません。ビショップの局面を練習させてそこを伸ばします。

右上の **「Save Version」→「Save & Run All (Commit)」** を押せば、ブラウザを閉じても最後まで回ります（約 11 時間）。

**はじめに入力（Add Input）を 1 つ付けてください。** プロジェクトの `stage6/kaggle_bishop_input/` の中身
（swb-core の wheel・`bundle.json`・`ppo_fcplus_u77352.onnx`・onnx の wheel）を Kaggle の「Datasets → New Dataset」で 1 つの Dataset にして、「Add Input」で付けます。
同じ中身をまとめた `stage6/kaggle_bishop_input.zip` をそのままアップロードしても構いません（Kaggle が展開します）。

- **Internet・GPU は要りません**（どちらも Off のままで回ります）。電話番号の確認をして GPU が使えるようになったら、Settings → Accelerator で「GPU T4 x2」を選ぶと速くなります。Internet を On にすると、スマホ通知と Dataset への自動保存も使えます。
- **相手デッキ**：SV AiRENA のランキング全体＋ランクマで当たった相手（約 250 デッキ）。ナイトメア・エルフは 2 倍、ビショップ（ミラー）は 1.5 倍多めに当てます。
- **保存**：結果は Output の `ppo/fc_bishop_v1/` に残ります。Secret の `KAGGLE_API_TOKEN` と `CKPT_DATASET`（ナイトメアとは別の名前、例 `ユーザー名/swb-ppo-bishop`）があれば Dataset にも上げるので、次回は「Save & Run All」だけで続きからです（Internet が要ります）。
  別の学習の `policy_latest.pt` が入力にあっても、`ppo_fcplus_u77352.onnx` より進んでいなければ使いません。
- 進み具合は ntfy でスマホに届きます（Internet が要ります。無ければ Output の `status.txt`）。
- 最後に、ビショップを持たせて探索 Bot（2/8）と、モデル単体と「探索＋モデルの価値」（ランクマの Bot と同じ打ち方）で、新しいモデルと始めたとき（u77352）を比べます。ランクマ用の ONNX は Output の `ppo/fc_bishop_v1/ppo_policy.onnx`。
"""

INTRO = {"nightmare": """
# 段階6：全結合 PPO（Kaggle 版、GPU なしでも回る）

段階3の PPO（u48007）の続きを、段階6の部品を入れて学習します。右上の **「Save Version」→「Save & Run All (Commit)」** を押せば、ブラウザを閉じても最後まで回ります。

**はじめに入力（Add Input）を 1 つ付けてください。** プロジェクトの `stage6/kaggle_input/` の中身（swb-core の wheel・`bundle.json`・`ppo_u48007.onnx`・onnx の wheel）を、
Kaggle の「Datasets → New Dataset」で 1 つの Dataset にして、このノートブックの「Add Input」で付けます。これがあれば **Internet も GPU も無しで**回ります。

- **GPU**：新しいアカウントは GPU が使えません。GPU なしでもそのまま回ります（ネットの計算も CPU なので、GPU ありより遅くなります）。使えるようになったら Settings → Accelerator で「GPU T4 x2」を選ぶだけです。
- **相手デッキ**：SV AiRENA のランキングに載っている全エージェントのデッキと、ランクマで当たった相手のデッキ（約 250 デッキ・約 310 種類のカード）。ランクマで初めて当たる相手のカードも、学習のうちに見ておけるようにしています。
- **部品**：隠れた情報（相手の手札・次ターンの疾走打点）を見る価値ネット、ランクマの探索が使う価値ヘッドへの蒸留、脅威の予測、UPGO、PFSP、苦手クラスを多めに。
- 学習時間はセッション上限（12 時間）から自動。結果は Output の `ppo/<RUN>/` に残ります。Secret の `KAGGLE_API_TOKEN` と `CKPT_DATASET` があれば Dataset にも上げるので、次回は「Save & Run All」だけで続きからです（Internet が要ります）。
- 進み具合は ntfy でスマホに届きます（Internet が要ります。無ければ Output の `status.txt` で見られます）。
- 最後に探索 Bot（2/8）と、モデル単体と「探索＋モデルの価値」（ランクマの Bot と同じ打ち方）で、新しいモデルと始めたときのモデルを比べます。ランクマ用の ONNX は Output の `ppo/<RUN>/ppo_policy.onnx`。
""",
    "bishop": BISHOP_INTRO}

cells = [
    md(INTRO[args.preset]),
    code(SETTINGS.replace("__NTFY__", args.ntfy_topic).replace("__RUN__", P["run"]).replace("__MY_DECK__", P["my_deck"])
         .replace("__INIT_GLOB__", P["init_glob"])),
    code("""
# 1. マシンの確認と、場所・学習時間・同時対戦数を決める
import os, glob, json, shutil, subprocess, sys, threading, urllib.request
from pathlib import Path
KROOT = Path(os.environ.get('KAGGLE_ROOT', '/kaggle'))   # 手元で試すときだけ変える
INP, WORK = KROOT / 'input', KROOT / 'working'
SRC = Path('/tmp/swb'); SRC.mkdir(parents=True, exist_ok=True)
RUN_DIR, LOGS, RESULTS = WORK / 'ppo' / RUN, WORK / 'ppo' / 'logs', WORK / 'results'
STATUS_FILE = WORK / 'status.txt'
for d in (RUN_DIR, LOGS, RESULTS):
    d.mkdir(parents=True, exist_ok=True)
STAMP = time.strftime('%Y%m%d_%H%M')

def cpu_cores():
    n = len(os.sched_getaffinity(0))
    try:  # コンテナの CPU 上限（cgroup v2）
        q, p = open('/sys/fs/cgroup/cpu.max').read().split()
        if q != 'max':
            n = min(n, max(1, int(int(q) / int(p))))
    except Exception:
        pass
    return n

CORES = cpu_cores()
GPU = subprocess.run('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader', shell=True, capture_output=True, text=True).stdout.strip()
TPU = bool(glob.glob('/dev/accel*') or os.environ.get('TPU_NAME'))
LIMIT_MIN = 540 if TPU else 720           # Kaggle の 1 セッション上限（TPU 9 時間、GPU/CPU 12 時間）
RESERVE_MIN = 45                          # 最後の評価・保存・Dataset へのアップロードに残す時間
AUTO_MINUTES = not TRAIN_MINUTES
if AUTO_MINUTES:   # 見込み（準備に 15 分）。学習を始める直前に、実際にかかった準備の時間で計算し直す
    TRAIN_MINUTES = int(LIMIT_MIN - RESERVE_MIN - (time.time() - T0) / 60 - 15)
if not ENVS:
    ENVS = min(8192, max(2048, CORES * 1024)) if GPU else 2048   # GPU なしはネットの計算も CPU なので少なめに
NET = 'cuda' if GPU else 'cpu'
TORCH_THREADS = 2 if GPU else CORES
BATCH = os.environ.get('KAGGLE_KERNEL_RUN_TYPE', '')
print(f'CPU {CORES} コア｜GPU {GPU or "なし"}{"｜TPU" if TPU else ""}｜学習 {TRAIN_MINUTES} 分｜同時対戦 {ENVS:,}｜実行の種類 {BATCH or "不明"}')
!free -g | head -2
if BATCH == 'Interactive':
    print('※ いまは対話セッションです。ブラウザを閉じると止まるので、長く回すときは「Save Version → Save & Run All」で実行してください')
if not GPU and not TPU:
    print('※ GPU なしで回します（ネットの計算も CPU）。GPU が使えるアカウントなら Settings → Accelerator で「GPU T4 x2」を選ぶと速くなります')
import socket
try:
    socket.create_connection(('pypi.org', 443), timeout=5).close(); NET_OK = True
except OSError:
    NET_OK = False
print('Internet:', 'あり' if NET_OK else 'なし（入力の wheel・bundle.json を使います。通知と Dataset への保存はしません）')
"""),
    code("# 2. " + NOTIFY_CELL.strip("\n")),
    code("""
# 3. Kaggle API（Secret の KAGGLE_API_TOKEN）があれば、CKPT_DATASET の最新版をダウンロードする
API = False
try:
    from kaggle_secrets import UserSecretsClient
    os.environ['KAGGLE_API_TOKEN'] = UserSecretsClient().get_secret('KAGGLE_API_TOKEN')
    API = True
except Exception as e:
    print('Kaggle API なし（Add-ons → Secrets に KAGGLE_API_TOKEN を入れると、Dataset への自動保存と読み込みができます）:', type(e).__name__)
DL = KROOT / 'tmp' / 'ckpt_download'
if API:
    !pip -q install -U kaggle
if API and CKPT_DATASET:
    shutil.rmtree(DL, ignore_errors=True); DL.mkdir(parents=True)
    r = subprocess.run(['kaggle', 'datasets', 'download', CKPT_DATASET, '-p', str(DL), '--unzip', '-q'], capture_output=True, text=True)
    print(r.stdout[-2000:], r.stderr[-2000:])
    print('ダウンロード:', sum(1 for _ in DL.rglob('*')), 'ファイル' if r.returncode == 0 else '（失敗。Dataset がまだ無いか、名前が違います。入力の中から探します）')
"""),
    code("""
# 4. 開始点を探して、作業フォルダ（Output）に用意する。優先順: last.pt（完全な続き）> policy_latest.pt（PPO の途中の方策）> ONNX > BC の best.pt
import torch
import fnmatch, zipfile
SEARCH = [p for p in (DL, INP) if p.exists()]
def walk_files(root):   # Kaggle の入力はリンクのこともあるので、リンクの先もたどる
    for d, _, fs in os.walk(root, followlinks=True):
        for f in fs:
            yield Path(d) / f
UNZ = KROOT / 'tmp' / 'input_unzipped'   # zip のまま入っていたら展開して探す
for z in [p for root in SEARCH for p in walk_files(root) if p.suffix == '.zip']:
    try:
        zipfile.ZipFile(z).extractall(UNZ / z.stem); print('展開しました:', z)
    except Exception as e:
        print('展開できません:', z, e)
if UNZ.exists():
    SEARCH.append(UNZ)
def show_inputs():
    print('入力（/kaggle/input）の中身:')
    n = 0
    for f in (walk_files(INP) if INP.exists() else []):
        print('  ', f); n += 1
        if n >= 50:
            print('   …'); break
    if n == 0:
        print('   （空です。右のパネルの「Add Input」で Dataset を付けてください）')
def find(name):
    return sorted({p for root in SEARCH for p in walk_files(root) if fnmatch.fnmatch(p.name, name)})
def pip_wheels(pattern, pkg):   # 入力の wheel を入れる（Python の版に合うものが入る）。無ければネットから
    for w in find(pattern):
        if subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall', str(w)], capture_output=True).returncode == 0:
            print(pkg, '←', w.name); return True
    if NET_OK:
        return subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', pkg]).returncode == 0
    return False
try:
    import onnx
except ImportError:
    if not pip_wheels('onnx-*.whl', 'onnx'):
        print('※ onnx が入れられません。ONNX からは始められず、最後の ONNX の書き出しもしません（policy_latest.pt は残ります）')

def load(p):
    try:
        return torch.load(p, map_location='cpu', weights_only=False)
    except Exception as e:
        print('読めません:', p, e); return {}


def run_of(st):
    return Path(str(st.get('args', {}).get('ckpt', ''))).name

def copy_dir(src, files=None):
    for f in src.iterdir():
        if files and f.name not in files:
            continue
        dst = RUN_DIR / f.name
        if f.is_dir():
            shutil.copytree(f, dst, dirs_exist_ok=True, copy_function=shutil.copyfile)
        elif not dst.exists() or f.stat().st_size != dst.stat().st_size or f.name.endswith('.jsonl') or f.suffix == '.pt':
            shutil.copyfile(f, dst)
    (RUN_DIR / 'pool').mkdir(exist_ok=True)
    for f in src.rglob('u[0-9][0-9][0-9][0-9][0-9][0-9][0-9].pt'):  # 平らに置いた相手プールも pool/ へ
        if not (RUN_DIR / 'pool' / f.name).exists():
            shutil.copyfile(f, RUN_DIR / 'pool' / f.name)

have = load(RUN_DIR / 'last.pt').get('update', -1) if (RUN_DIR / 'last.pt').exists() else -1
full, full_upd = None, have
for p in find('last.pt'):
    st = load(p); upd = st.get('update', -1)
    print(f'  last.pt: {p}（更新 {upd:,} 回、RUN={run_of(st) or "?"}）')
    if run_of(st) in (RUN, '') and upd > full_upd:
        full, full_upd = p, upd
def upd_of(p):
    return int(''.join(c for c in Path(p).stem if c.isdigit()) or 0)
onx = [Path(INIT_ONNX)] if INIT_ONNX else sorted(find('__INIT_GLOB__'), key=upd_of)
onx_upd = upd_of(onx[-1]) if onx else -1
if onx:
    print(f'  ONNX: {onx[-1]}（更新 {onx_upd:,} 回）')
warm, warm_upd = None, max(have, full_upd, onx_upd)   # 別の学習の policy_latest.pt は、始める ONNX より進んでいるときだけ使う
for p in find('policy_latest.pt'):
    upd = load(p).get('update', -1)
    print(f'  policy_latest.pt: {p}（更新 {upd:,} 回）')
    if upd > warm_upd:
        warm, warm_upd = p, upd

INIT = ANCHOR = ''
if warm:   # last.pt より進んだ方策しか無いとき（Drive から policy_latest.pt だけ持ってきた等）は、その方策から回数を引き継いで始める
    shutil.rmtree(RUN_DIR, ignore_errors=True); RUN_DIR.mkdir(parents=True)
    copy_dir(warm.parent, {'history.jsonl', 'eval.jsonl', 'anchor.pt'})
    INIT = str(warm)
    print(f'PPO の方策から続けます: {warm}（更新 {warm_upd:,} 回。最適化の状態は新しく作ります）')
elif full:
    copy_dir(full.parent)
    print(f'続きから再開します: {full}（更新 {full_upd:,} 回）')
elif have >= 0:
    print(f'作業フォルダの last.pt から続けます（更新 {have:,} 回）')

def onnx_to_pt(src, dst):   # 段階3の ONNX（BCNet）から重みを戻す
    import onnx, onnx.numpy_helper as nh
    w = {i.name: torch.from_numpy(nh.to_array(i).copy()) for i in onnx.load(str(src)).graph.initializer}
    upd = upd_of(src)
    torch.save({'model': {k: w[k] for k in ('body.0.weight', 'body.0.bias', 'body.2.weight', 'body.2.bias', 'policy.weight', 'policy.bias', 'value.weight', 'value.bias')},
                'args': {'hidden': w['body.0.weight'].shape[0], 'hidden2': w['body.2.weight'].shape[0]}, 'update': upd, 'source': str(src)}, dst)

resume = (RUN_DIR / 'last.pt').exists()
if not resume and not INIT:
    if onx:
        INIT = str(KROOT / 'tmp' / 'init_from_onnx.pt'); Path(INIT).parent.mkdir(parents=True, exist_ok=True)
        onnx_to_pt(onx[-1], INIT)
        print(f'ONNX から重みを戻して始めます: {onx[-1]}（更新 {load(INIT)["update"]:,} 回）')
if not resume and not INIT:
    if not BC_INIT:
        c = find('best.pt')
        print('見つけた best.pt:', [str(p) for p in c])
        BC_INIT = str(c[0]) if c else ''
    if not BC_INIT:
        show_inputs()
        raise SystemExit('続き（last.pt / policy_latest.pt）も BC の best.pt も見つかりません。Dataset に入れて、右の Add Input で付けてください')
    INIT = BC_INIT
    print('BC から始めます:', BC_INIT)
if resume or warm:   # 定点評価の基準（開始時の BC）
    if not (RUN_DIR / 'anchor.pt').exists():
        a = find('anchor.pt') or ([Path(BC_INIT)] if BC_INIT else find('best.pt'))
        if a:
            shutil.copyfile(a[0], RUN_DIR / 'anchor.pt')
        else:
            print('※ BC（anchor.pt か best.pt）が見つからないので、定点評価の「BC に」は開始時の方策との勝率になります')
    if warm and (RUN_DIR / 'anchor.pt').exists():
        ANCHOR = str(KROOT / 'tmp' / 'anchor_bc.pt'); Path(ANCHOR).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(RUN_DIR / 'anchor.pt', ANCHOR)
if resume:
    (RUN_DIR / 'pool').mkdir(exist_ok=True)
    if not list((RUN_DIR / 'pool').glob('u*.pt')):  # 相手プールが空なら BC を入れておく（過去の自分の相手がいないと止まるため）
        shutil.copyfile(RUN_DIR / 'anchor.pt', RUN_DIR / 'pool' / 'u0000000.pt')
"""),
    code("""
# 5. swb-core（2.1.0-rc.3、段階0〜3と同じ）と wheel を用意する。wheel が入力に無ければビルドする（数分）
COMMIT = 'f6b67e82b28889f0355bb3f59b647ba340b7bbc5'
CORE = Path('/tmp/swb-core')
bundle = find('bundle.json')
if bundle:   # 入力に bundle.json があればネットなしでも動く
    (CORE / 'data').mkdir(parents=True, exist_ok=True); shutil.copyfile(bundle[0], CORE / 'data' / 'bundle.json')
else:
    !rm -rf {CORE} && git clone -q https://github.com/SZBAI/swb-core {CORE} && cd {CORE} && git checkout -q {COMMIT} && git log -1 --format='%H %ad'
whl = []
for w in find('swb_core-2.1.0rc3-*.whl') + sorted((WORK / 'wheels').glob('swb_core-2.1.0rc3-*.whl')):   # Python の版に合う wheel を探す
    if subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--force-reinstall', '--no-deps', str(w)], capture_output=True).returncode == 0:
        whl = [w]; break
if not whl and not NET_OK:
    raise SystemExit(f'Python {sys.version.split()[0]} に合う swb-core の wheel が入力にありません。Internet を On にするか（ビルドします）、kaggle_input の wheel を入力に付けてください')
if not whl:
    if not (CORE / 'Cargo.toml').exists():
        !rm -rf {CORE} && git clone -q https://github.com/SZBAI/swb-core {CORE} && cd {CORE} && git checkout -q {COMMIT}
    !curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q
    os.environ['PATH'] = os.path.expanduser('~/.cargo/bin') + ':' + os.environ['PATH']
    !pip -q install 'maturin>=1.5,<2'
    !cd {CORE} && maturin build --release -o {WORK}/wheels
    whl = sorted((WORK / 'wheels').glob('swb_core-2.1.0rc3-*.whl'))
    !pip -q install --force-reinstall --no-deps {whl[0]}
if not bundle and not (CORE / 'data' / 'bundle.json').exists():
    raise SystemExit('bundle.json がありません。kaggle_input の bundle.json を入力に付けてください')
import swb_core; print('swb_core OK', whl[0].name)
"""),
    md("## スクリプト（実行するとファイルに書き出されるだけです）"),
    code("%%writefile /tmp/swb/opponent_decks.json\n" + (ROOT / "data" / "opponent_decks.json").read_text(encoding="utf-8")),
    code("%%writefile /tmp/swb/train_decks.json\n" + (ROOT / "data" / "train_decks_all.json").read_text(encoding="utf-8")),
    embed(ROOT / "stage2" / "train_bc.py"),
    embed(HERE / "plus.py"),
    embed(ROOT / "stage3" / "train_ppo.py"),
    embed(ROOT / "stage3" / "eval_ppo.py"),
    embed(ROOT / "stage4" / "exit_common.py"),
    embed(ROOT / "stage4" / "eval_exit.py"),
    md("## A. PPO 学習（`TRAIN_MINUTES` 分）"),
    code(RUN_LOGGED.strip("\n") + """

train_minutes = int(LIMIT_MIN - RESERVE_MIN - (time.time() - T0) / 60) if AUTO_MINUTES else TRAIN_MINUTES  # 自動なら準備にかかった時間を差し引く
train_minutes = max(5, train_minutes)
deadline = time.time() + train_minutes * 60
start_upd = load(RUN_DIR / 'last.pt').get('update', 0) if resume else load(INIT).get('update', 0)
notify(f'{RUN} 開始', f"{'続きから（更新 ' + format(start_upd, ',') + ' 回）' if start_upd else 'BC から'}｜学習 {hm(train_minutes * 60)}｜"
       f"CPU {CORES} コア・{GPU or 'GPU なし'}｜同時対戦 {ENVS:,}", ['rocket'])
cmd = [sys.executable, '-B', 'train_ppo.py', '--core', str(CORE), '--ckpt', str(RUN_DIR), '--decks', str(SRC / 'train_decks.json'),
       '--deck-weighting', 'uniform', '--my-deck', MY_DECK, '--envs', str(ENVS), '--threads', str(CORES), '--learn', LEARN,
       '--max-minutes', str(train_minutes), '--log-every', '10' if NET == 'cpu' else '50', '--device', NET, '--torch-threads', str(TORCH_THREADS)]
for k, v in PLUS.items():
    cmd += ['--' + k.replace('_', '-'), str(v)]
if CLASS_BOOST:
    cmd += ['--class-boost', CLASS_BOOST]
if not resume:
    cmd += ['--init', INIT] + (['--anchor', ANCHOR] if ANCHOR else [])
with Reporter(deadline):
    rc = run_logged(cmd, LOGS / f'{RUN}_train_{STAMP}.log')
if rc != 0:
    write_status('学習が失敗', status_text())
    notify(f'{RUN} 学習が止まりました', f'終了コード {rc}。ログ: ppo/logs/{RUN}_train_{STAMP}.log\\n' + status_text(), ['warning'])
    raise SystemExit(f'train_ppo.py が終了コード {rc} で止まりました（ログを見てください）')
"""),
    md("## B. 評価（探索 Bot に、21 デッキ・先後入れ替え。PPO 最新と開始時の BC を同じ対局で比べる）"),
    code("""
models = ','.join(str(RUN_DIR / m) for m in ('policy_latest.pt', 'anchor.pt') if (RUN_DIR / m).exists())
write_status('評価中', status_text())
rc = run_logged([sys.executable, '-B', 'eval_ppo.py', '--core', str(CORE), '--model', models, '--my-deck', MY_DECK,
                 '--decks', str(SRC / 'opponent_decks.json'), '--pairs', str(EVAL_PAIRS), '--opponents', 'teacher:2:8',
                 '--workers', str(CORES), '--out', '/tmp/swb/eval.json'], LOGS / f'{RUN}_eval_{STAMP}.log')
print('評価の終了コード', rc)
# 探索＋モデルの価値（ランクマの Bot と同じ打ち方）対 探索だけ
for k, m in (('latest', 'policy_latest.pt'), ('start', 'anchor.pt')):
    if (RUN_DIR / m).exists():
        run_logged([sys.executable, '-B', 'eval_exit.py', '--core', str(CORE), '--a', str(RUN_DIR / m), '--b', 'teacher', '--my-deck', MY_DECK, '--decks', str(SRC / 'opponent_decks.json'),
                    '--pairs', str(SEARCH_PAIRS), '--threads', str(CORES), '--out', f'/tmp/swb/search_{k}.json'], LOGS / f'{RUN}_eval_{STAMP}.log')
"""),
    code("""
# C. 結果をまとめて Output に保存し、Dataset に新しいバージョンとして上げ、スマホに通知する
hist = read_jsonl(RUN_DIR / 'history.jsonl')
evals = read_jsonl(RUN_DIR / 'eval.jsonl')
ev = json.load(open('/tmp/swb/eval.json')) if os.path.exists('/tmp/swb/eval.json') else {'models': {}}
name = {'policy_latest.pt': 'ppo_latest', 'policy_best.pt': 'ppo_best', 'anchor.pt': 'bc'}
summary = {'run': RUN, 'platform': f'kaggle {GPU or "cpu"} {CORES} cores', 'updates': hist[-1]['update'] if hist else 0,
           'games': hist[-1]['games'] if hist else 0, 'samples': hist[-1]['samples'] if hist else 0,
           'last': {k: round(hist[-1][k], 4) for k in ('ent', 'kl', 'clipfrac', 'explained_var')} if hist else {},
           'checkpoints': [{'update': e['update'], 'vs_bc': e['vs_bc']['win_rate'], 'vs_past': e.get('vs_past', {}).get('win_rate'),
                            'vs_random': e['vs_random']['win_rate']} for e in evals[-8:]],
           'vs_teacher': {name[os.path.basename(m)]: r['teacher:2:8']['win_rate'] for m, r in ev['models'].items()},
           'vs_teacher_by_class': {name[os.path.basename(m)]: r['teacher:2:8']['by_class'] for m, r in ev['models'].items()}}
summary['search_plus_value_vs_teacher'] = {k: json.load(open(f'/tmp/swb/search_{k}.json'))['win_rate']
                                           for k in ('latest', 'start') if os.path.exists(f'/tmp/swb/search_{k}.json')}
summary['last'].update({k: round(hist[-1][k], 4) for k in ('explained_var_public', 'vf_oracle', 'threat') if hist and k in hist[-1]})
path = RESULTS / f'stage6_{RUN}_{STAMP}.json'
json.dump({'summary': summary, 'eval': ev, 'evals': evals}, open(path, 'w'), indent=2, ensure_ascii=False)
print(path); print(json.dumps(summary, indent=1, ensure_ascii=False))

saved = 'Output のみ'
if API and CKPT_DATASET and NET_OK:
    # 続きに要るもの（last.pt・anchor・方策・記録・ONNX・wheel）と、相手プールの新しい 20 個＋BC を平らに置いて上げる
    up = KROOT / 'tmp' / 'ckpt_upload'
    shutil.rmtree(up, ignore_errors=True); up.mkdir(parents=True)
    for f in ('last.pt', 'anchor.pt', 'policy_latest.pt', 'policy_best.pt', 'history.jsonl', 'eval.jsonl',
              'ppo_policy.onnx', 'ppo_policy_best.onnx', 'ppo_policy.json'):
        if (RUN_DIR / f).exists():
            shutil.copyfile(RUN_DIR / f, up / f)
    pool = sorted((RUN_DIR / 'pool').glob('u*.pt'))
    for f in pool[:1] + pool[1:][-20:]:
        shutil.copyfile(f, up / f.name)
    shutil.copyfile(whl[0], up / whl[0].name)
    shutil.copyfile(path, up / 'latest_result.json')
    owner, slug = CKPT_DATASET.split('/')
    (up / 'dataset-metadata.json').write_text(json.dumps({'title': slug, 'id': CKPT_DATASET, 'licenses': [{'name': 'CC0-1.0'}]}))
    msg = f"{RUN} 更新 {summary['updates']:,} 回"
    r = subprocess.run(['kaggle', 'datasets', 'version', '-p', str(up), '-m', msg, '-q'], capture_output=True, text=True)
    if r.returncode != 0:  # まだ無ければ作る（非公開）
        print(r.stdout[-1500:], r.stderr[-1500:])
        r = subprocess.run(['kaggle', 'datasets', 'create', '-p', str(up), '-q'], capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:])
    saved = f'Dataset {CKPT_DATASET} に保存' if r.returncode == 0 else 'Dataset への保存に失敗（Output には残っています）'

vt = summary['vs_teacher']
text = (f"更新 {summary['updates']:,} 回・通算 {summary['games'] / 1e6:.2f}M 局｜{saved}\\n"
        + (f"探索 Bot に（単体）: 新 {vt.get('ppo_latest', float('nan')):.1%}・開始時 {vt.get('bc', float('nan')):.1%}\\n" if vt else '')
        + (f"探索＋価値: 新 {summary['search_plus_value_vs_teacher'].get('latest', float('nan')):.1%}・開始時 {summary['search_plus_value_vs_teacher'].get('start', float('nan')):.1%}\\n"
           if summary['search_plus_value_vs_teacher'] else '')
        + status_text())
write_status('完了', text)
notify(f'{RUN} 完了', text, ['white_check_mark'])
"""),
]

for c in cells:   # 版ごとの値を埋める
    c["source"] = [ln.replace("__INIT_GLOB__", P["init_glob"]) for ln in c["source"]]

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}, "kaggle": {"accelerator": "nvidiaTeslaT4" if P["gpu"] else "none", "isInternetEnabled": P["gpu"],
                                                                  "isGpuEnabled": P["gpu"], "language": "python", "sourceType": "notebook"}},
      "nbformat": 4, "nbformat_minor": 4}
out = HERE / P["out"]
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(out)

# Kaggle API で push（起動）するときの設定。kaggle kernels push -p stage6/kaggle
kdir = HERE / P["kdir"]
kdir.mkdir(exist_ok=True)
(kdir / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{args.kaggle_user}/{args.slug}", "title": args.slug, "code_file": "../" + P["out"], "language": "python",
    "kernel_type": "notebook", "is_private": True, "enable_gpu": P["gpu"], "enable_internet": P["gpu"],
    "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1) + "\n", encoding="utf-8")
print(kdir / "kernel-metadata.json")
