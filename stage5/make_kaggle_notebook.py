"""stage5_kaggle.ipynb（Kaggle Notebook 版の段階5、無料の GPU T4 x2）と、Kaggle API で起動するための kaggle/kernel-metadata.json を作る。
スクリプト本体は埋め込むので、スクリプトを直したらこれを実行し直す。

    python -B stage5/make_kaggle_notebook.py [--ntfy-topic swb-ppo-xxxx] [--kaggle-user NAME]

Colab 版（make_notebook.py）との違い（段階3の Kaggle 版と同じ作り）:
- Drive の代わりに、チェックポイントは Kaggle Dataset（CKPT_DATASET）に置く。Secret の KAGGLE_API_TOKEN があれば始めに最新版を読み、
  終わりに新しいバージョンとして上げる。無ければ入力（/kaggle/input）から探して始め、結果は /kaggle/working（バージョンの出力）に残す。
- 写す元（段階3の全結合 PPO）は入力から探す。policy_latest.pt（全結合）か、ppo_u*.onnx（ONNX から重みを戻す）。
- セッション上限（GPU 12 時間）から学習時間を自動で決める。同時対戦数は CPU コア数から（4 コアで 4,096）。T4 は float16 で計算する。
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
ap.add_argument("--slug", default="swb-tf-ppo")
args = ap.parse_args()


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {"trusted": True}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def embed(path: Path, name: str | None = None):
    return code(f"%%writefile /tmp/swb/{name or path.name}\n" + path.read_text(encoding="utf-8"))


def write_json(path: Path, name: str):
    return code(f"%%writefile /tmp/swb/{name}\n" + path.read_text(encoding="utf-8"))


SETTINGS = """
# 設定（必要なら変えてから「Save Version → Save & Run All」）
import time; T0 = time.time()  # セッション開始の目安（学習時間の自動計算に使う）
RUN = 'tf_v1'                # 学習の名前。同じ名前なら前回の続きから
MY_DECK = 'Nightmare-Champ'  # 仕上げたいデッキ。定点評価と最後の探索 Bot 戦はこのデッキで測る（段階3と同じ条件）
MY_DECK_FRAC = 0.2           # 学習で自分の席にこのデッキを配る割合。残りは全クラスのデッキから（全クラス対全クラス）
CKPT_DATASET = ''            # 続きを置く Kaggle Dataset（'ユーザー名/swb-tf' の形）。Secret の KAGGLE_API_TOKEN があれば、始めに最新版を読み、終わりに新しいバージョンを上げる
DISTILL_FROM = ''            # 写す元。空なら入力の中から全結合の policy_latest.pt か ppo_u*.onnx（番号が一番大きいもの）を探す
DISTILL_UPDATES = 300        # 写しの更新回数。0 = ゼロから PPO（写す元は要らない）
D_MODEL, LAYERS = 256, 4     # Transformer の幅と層の数（新しい RUN のときだけ効く）
TRAIN_MINUTES = 0            # 学習時間（分）。0 = セッション上限から自動（GPU 12 時間なら約 10 時間半）
ENVS = 0                     # 同時対戦数。0 = CPU コア数から自動（4 コアで 4,096）
LEARN = 'both'
REFRESH_DECKS = True         # 始めに SV AiRENA から「ランクマで当たった相手」のデッキを取り直す（Internet を On に。失敗したら埋め込みの一覧）
MY_AGENTS = 'swbai'          # ランクマの相手を集める自分のエージェント（名前の頭か agentId）
EVAL_PAIRS = 105             # 最後の評価の対局数（先後入れ替えで 2 倍の 210 局）。4 コアで 20 分ほど
NTFY_TOPIC = '__NTFY__'  # スマホ通知の宛先（ntfy アプリでこの名前を購読）。'' で通知なし
NOTIFY_MINUTES = 60          # 途中経過を通知する間隔（分）
"""

cells = [
    md("""
# 段階5：Transformer 版の PPO 自己対戦（Kaggle 版・無料の GPU）

Colab 版（`stage5_colab.ipynb`）と同じ学習を Kaggle Notebook の無料 GPU で回します。Colab で段階4を回したままでも並行して動かせます。

**はじめに 1 回だけ**
1. 写す元（段階3の全結合 PPO）を Kaggle Dataset にします。Drive の `swb/ppo/nm_v1/policy_latest.pt`（無ければ ONNX の `ppo_u48007.onnx` など）を、Kaggle の「Datasets → New Dataset」でアップロードします（非公開で OK）。
2. このノートブックの右側で **Accelerator を「GPU T4 x2」、Internet を On**、「Add Input」で 1 の Dataset を付けます。
3. （おすすめ）「Add-ons → Secrets」に `KAGGLE_API_TOKEN`（Kaggle の Settings → API で作るトークン）を入れ、下の `CKPT_DATASET` に `'ユーザー名/swb-tf'` と書きます。終わるたびに続きを Dataset に保存し、次回はそこから読みます。

**毎回**：右上の **「Save Version」→「Save & Run All (Commit)」** を押すだけ。ブラウザを閉じても最後まで回ります。

- 学習時間はセッション上限（12 時間）から自動で決め、終わる 50 分前に止めて評価と保存をします。GPU は週 30 時間なので、1 週間に 2 回半ほど回せます。
- 結果はこのバージョンの出力（Output）の `tf/<RUN>/` に残ります（`CKPT_DATASET` があれば Dataset にも）。
- 進み具合は **スマホの ntfy アプリ**に届きます（`NTFY_TOPIC` を購読。`https://ntfy.sh/<NTFY_TOPIC>` をブラウザで開いても見られます）。
- T4 は A100 より 1 更新がずっと遅くなります（見込みで 1 更新 30 秒前後、推測）。1 回のセッションでおよそ 1,000〜1,300 更新です。遅すぎるときは `D_MODEL, LAYERS = 192, 3` などに下げて `RUN` を変えてください。
"""),
    code(SETTINGS.replace("__NTFY__", args.ntfy_topic)),
    code("""
# 1. マシンの確認と、場所・学習時間・同時対戦数を決める
import os, glob, json, shutil, subprocess, sys, threading, urllib.request
from pathlib import Path
KROOT = Path(os.environ.get('KAGGLE_ROOT', '/kaggle'))   # 手元で試すときだけ変える
INP, WORK = KROOT / 'input', KROOT / 'working'
SRC = Path('/tmp/swb'); SRC.mkdir(parents=True, exist_ok=True)
RUN_DIR, LOGS, RESULTS = WORK / 'tf' / RUN, WORK / 'tf' / 'logs', WORK / 'results'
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
try:
    GPU_GB = int(subprocess.run(['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split()[0]) / 1024
except Exception:
    GPU_GB = 0
LIMIT_MIN, RESERVE_MIN = 720, 50          # Kaggle の 1 セッション上限（GPU 12 時間）と、最後の評価・保存に残す時間
AUTO_MINUTES = not TRAIN_MINUTES
if AUTO_MINUTES:   # 見込み（準備に 15 分）。学習を始める直前に計算し直す
    TRAIN_MINUTES = int(LIMIT_MIN - RESERVE_MIN - (time.time() - T0) / 60 - 15)
if not ENVS:
    ENVS = min(8192, max(2048, CORES * 1024))
MICRO_BATCH = 4096 if GPU_GB >= 70 else 2048 if GPU_GB >= 35 else 1024   # 足りなければ学習中に自動で半分にする
BATCH = os.environ.get('KAGGLE_KERNEL_RUN_TYPE', '')
print(f'CPU {CORES} コア｜GPU {GPU or "なし"}｜学習 {TRAIN_MINUTES} 分｜同時対戦 {ENVS:,}｜1 回 {MICRO_BATCH:,} 局面ずつ学習｜実行の種類 {BATCH or "不明"}')
!free -g | head -2
if BATCH == 'Interactive':
    print('※ いまは対話セッションです。ブラウザを閉じると止まるので、長く回すときは「Save Version → Save & Run All」で実行してください')
if not GPU:
    raise SystemExit('GPU がありません。右の Settings → Accelerator で「GPU T4 x2」を選んでください（Transformer は CPU だと遅すぎます）')
"""),
    code("# 2. " + NOTIFY_CELL.strip("\n").replace("BC に", "全結合に")),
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
# 4. 続き（last.pt）と写す元を探す
import torch
SEARCH = [p for p in (DL, INP) if p.exists()]

def load(p):
    try:
        return torch.load(p, map_location='cpu', weights_only=False)
    except Exception as e:
        print('読めません:', p, e); return {}

def find(name):
    return [p for root in SEARCH for p in sorted(root.rglob(name))]

def run_of(st):
    return Path(str(st.get('args', {}).get('ckpt', ''))).name

have = load(RUN_DIR / 'last.pt').get('update', -1) if (RUN_DIR / 'last.pt').exists() else -1
full, full_upd = None, have
for p in find('last.pt'):
    st = load(p); upd = st.get('update', -1)
    print(f'  last.pt: {p}（更新 {upd:,} 回、RUN={run_of(st) or "?"}、{"Transformer" if "cfg" in st else "全結合"}）')
    if 'cfg' in st and run_of(st) in (RUN, '') and upd > full_upd:
        full, full_upd = p, upd
if full:   # 続きを作業フォルダ（Output）に写す。平らに置いた相手プールは pool/ へ
    (RUN_DIR / 'pool').mkdir(exist_ok=True)
    for f in full.parent.iterdir():
        if f.is_file():
            dst = RUN_DIR / 'pool' / f.name if (f.name.startswith('u') and f.name[1:8].isdigit()) else RUN_DIR / f.name
            shutil.copyfile(f, dst)
        elif f.name == 'pool':
            shutil.copytree(f, RUN_DIR / 'pool', dirs_exist_ok=True, copy_function=shutil.copyfile)
    print(f'続きから再開します: {full}（更新 {full_upd:,} 回）')
elif have >= 0:
    print(f'作業フォルダの last.pt から続けます（更新 {have:,} 回）')
resume = (RUN_DIR / 'last.pt').exists()

def onnx_to_pt(src, dst):   # 段階3の ONNX（BCNet）から重みを戻す
    import onnx, onnx.numpy_helper as nh
    w = {i.name: torch.from_numpy(nh.to_array(i).copy()) for i in onnx.load(str(src)).graph.initializer}
    h1, h2 = w['body.0.weight'].shape[0], w['body.2.weight'].shape[0]
    torch.save({'model': {k: w[k] for k in ('body.0.weight', 'body.0.bias', 'body.2.weight', 'body.2.bias', 'policy.weight', 'policy.bias', 'value.weight', 'value.bias')},
                'args': {'hidden': h1, 'hidden2': h2}, 'source': str(src)}, dst)

if not DISTILL_FROM and DISTILL_UPDATES and not resume:
    pts = [p for p in find('policy_latest.pt') + find('policy_best.pt') if load(p).get('arch') != 'tf']
    onx = sorted(find('ppo_u*.onnx') + find('ppo_policy*.onnx'), key=lambda p: int(''.join(c for c in p.stem if c.isdigit()) or 0))
    if pts:
        DISTILL_FROM = str(max(pts, key=lambda p: load(p).get('update', 0)))
    elif onx:
        !pip -q install onnx
        DISTILL_FROM = str(KROOT / 'tmp' / 'distill_from.pt'); Path(DISTILL_FROM).parent.mkdir(parents=True, exist_ok=True)
        onnx_to_pt(onx[-1], DISTILL_FROM)
        print('ONNX から重みを戻しました:', onx[-1])
if resume:
    st = load(RUN_DIR / 'last.pt')
    if st.get('update', 0) < st.get('distill_updates', 0):   # 写しの途中なら写す元が要る
        DISTILL_FROM = DISTILL_FROM or str(RUN_DIR / 'anchor.pt')
elif DISTILL_UPDATES and not DISTILL_FROM:
    raise SystemExit('写す元（段階3の全結合 PPO の policy_latest.pt か ppo_u*.onnx）が入力にありません。Dataset にして「Add Input」で付けるか、DISTILL_UPDATES = 0 にしてください')
print('写す元（定点評価の基準も）:', DISTILL_FROM or '（なし）')
"""),
    code("""
# 5. swb-core（2.1.0-rc.3、段階0〜4と同じ）と wheel を用意する。wheel が入力に無ければビルドする（数分）
COMMIT = 'f6b67e82b28889f0355bb3f59b647ba340b7bbc5'
CORE = Path('/tmp/swb-core')
bundle = find('bundle.json')
if bundle:   # 入力に bundle.json があればネットなしでも動く
    (CORE / 'data').mkdir(parents=True, exist_ok=True); shutil.copyfile(bundle[0], CORE / 'data' / 'bundle.json')
else:
    !rm -rf {CORE} && git clone -q https://github.com/SZBAI/swb-core {CORE} && cd {CORE} && git checkout -q {COMMIT} && git log -1 --format='%H %ad'
whl = find('swb_core-2.1.0rc3-*.whl') + sorted((WORK / 'wheels').glob('swb_core-2.1.0rc3-*.whl'))
if not whl:
    if not (CORE / 'Cargo.toml').exists():
        !rm -rf {CORE} && git clone -q https://github.com/SZBAI/swb-core {CORE} && cd {CORE} && git checkout -q {COMMIT}
    !curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q
    os.environ['PATH'] = os.path.expanduser('~/.cargo/bin') + ':' + os.environ['PATH']
    !pip -q install 'maturin>=1.5,<2'
    !cd {CORE} && maturin build --release -o {WORK}/wheels
    whl = sorted((WORK / 'wheels').glob('swb_core-2.1.0rc3-*.whl'))
!pip -q install --force-reinstall --no-deps {whl[0]}
!pip -q install onnx onnxruntime
import swb_core; print('swb_core OK', whl[0].name)
"""),
    md("## スクリプト（実行するとファイルに書き出されるだけです）"),
    write_json(ROOT / "data" / "opponent_decks.json", "opponent_decks.json"),
    write_json(ROOT / "data" / "train_decks.json", "train_decks.json"),
    write_json(ROOT / "data" / "cards.json", "cards.json"),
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
                         '--cards', 'cards.json', '--out', 'train_decks_new.json'], cwd=str(SRC)).returncode
    if rc == 0:
        os.replace(SRC / 'train_decks_new.json', SRC / 'train_decks.json')
    else:
        print('取り直せなかったので、埋め込みの一覧を使います（Internet が Off かもしれません）')
shutil.copyfile(SRC / 'train_decks.json', RUN_DIR / f'train_decks_{STAMP}.json')
"""),
    md("## A. 学習（写し → PPO、セッション上限まで）"),
    code(RUN_LOGGED.strip("\n") + """

train_minutes = int(LIMIT_MIN - RESERVE_MIN - (time.time() - T0) / 60) if AUTO_MINUTES else TRAIN_MINUTES
train_minutes = max(5, train_minutes)
deadline = time.time() + train_minutes * 60
start_upd = load(RUN_DIR / 'last.pt').get('update', 0) if resume else 0
notify(f'{RUN} 開始（Kaggle・Transformer）', f"{'続きから（更新 ' + format(start_upd, ',') + ' 回）' if resume else '最初から'}｜学習 {hm(train_minutes * 60)}｜"
       f"CPU {CORES} コア・{GPU}｜同時対戦 {ENVS:,}", ['rocket'])
cmd = [sys.executable, '-B', 'train_ppo_tf.py', '--core', str(CORE), '--ckpt', str(RUN_DIR),
       '--decks', str(SRC / 'train_decks.json'), '--eval-decks', str(SRC / 'opponent_decks.json'), '--my-deck', MY_DECK,
       '--my-deck-frac', str(MY_DECK_FRAC), '--envs', str(ENVS), '--threads', str(CORES), '--learn', LEARN,
       '--distill-updates', str(DISTILL_UPDATES), '--d-model', str(D_MODEL), '--layers', str(LAYERS),
       '--micro-batch', str(MICRO_BATCH), '--max-minutes', str(train_minutes), '--log-every', '50']
if DISTILL_FROM:
    cmd += ['--distill-from', DISTILL_FROM]
with Reporter(deadline):
    rc = run_logged(cmd, LOGS / f'{RUN}_train_{STAMP}.log')
if rc != 0:   # 止めずに評価・保存へ進む（それまでの続きを Dataset に残すため）
    write_status('学習が失敗', status_text())
    notify(f'{RUN} 学習が止まりました（Kaggle）', f'終了コード {rc}。ログ: tf/logs/{RUN}_train_{STAMP}.log\\n' + status_text(), ['warning'])
"""),
    md("## B. 評価（探索 Bot 2/8 に、ナイトメア対 21 デッキ・先後入れ替え。Transformer の最新・最高と全結合を同じ対局で比べる）"),
    code("""
models = ','.join(str(RUN_DIR / m) for m in ('policy_latest.pt', 'policy_best.pt', 'anchor.pt') if (RUN_DIR / m).exists())
write_status('評価中', status_text())
rc = run_logged([sys.executable, '-B', 'eval_ppo.py', '--core', str(CORE), '--model', models, '--my-deck', MY_DECK,
                 '--decks', str(SRC / 'opponent_decks.json'), '--pairs', str(EVAL_PAIRS), '--opponents', 'teacher:2:8',
                 '--workers', str(CORES), '--out', '/tmp/swb/eval.json'], LOGS / f'{RUN}_eval_{STAMP}.log')
print('評価の終了コード', rc)
"""),
    code("""
# C. 結果をまとめて Output に保存し、Dataset に新しいバージョンとして上げ、スマホに通知する
hist = read_jsonl(RUN_DIR / 'history.jsonl')
evals = read_jsonl(RUN_DIR / 'eval.jsonl')
ev = json.load(open('/tmp/swb/eval.json')) if os.path.exists('/tmp/swb/eval.json') else {'models': {}}
name = {'policy_latest.pt': 'tf_latest', 'policy_best.pt': 'tf_best', 'anchor.pt': 'mlp'}
h = hist[-1] if hist else {}
summary = {'run': RUN, 'platform': f'kaggle {GPU} {CORES} cores', 'updates': h.get('update', 0), 'phase': h.get('phase'),
           'games': h.get('games', 0), 'samples': h.get('samples', 0),
           'speed': {k: h.get(k) for k in ('rollout_s', 'update_s')},
           'last': {k: round(h[k], 4) for k in ('ent', 'kl', 'clipfrac', 'explained_var', 'distill_acc') if k in h},
           'checkpoints': [{'update': e['update'], 'vs_mlp': e['vs_bc']['win_rate'], 'vs_past': e.get('vs_past', {}).get('win_rate'),
                            'vs_random': e['vs_random']['win_rate']} for e in evals[-8:]],
           'vs_teacher': {name[os.path.basename(m)]: r['teacher:2:8']['win_rate'] for m, r in ev['models'].items()},
           'vs_teacher_by_class': {name[os.path.basename(m)]: r['teacher:2:8']['by_class'] for m, r in ev['models'].items()}}
path = RESULTS / f'stage5_{RUN}_{STAMP}.json'
json.dump({'summary': summary, 'eval': ev, 'evals': evals}, open(path, 'w'), indent=2, ensure_ascii=False)
print(path); print(json.dumps(summary, indent=1, ensure_ascii=False))

saved = 'Output のみ'
if API and CKPT_DATASET and (RUN_DIR / 'last.pt').exists():
    # 続きに要るもの（last.pt・anchor・方策・記録・ONNX・wheel）と、相手プールの新しい 10 個＋最初の 1 個を平らに置いて上げる
    up = KROOT / 'tmp' / 'ckpt_upload'
    shutil.rmtree(up, ignore_errors=True); up.mkdir(parents=True)
    for f in ('last.pt', 'anchor.pt', 'policy_latest.pt', 'policy_best.pt', 'history.jsonl', 'eval.jsonl',
              'ppo_policy.onnx', 'ppo_policy_best.onnx', 'ppo_policy.json'):
        if (RUN_DIR / f).exists():
            shutil.copyfile(RUN_DIR / f, up / f)
    pool = sorted((RUN_DIR / 'pool').glob('u*.pt'))
    for f in pool[:1] + pool[1:][-10:]:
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
        + (f"探索 Bot に: Transformer {vt.get('tf_latest', float('nan')):.1%}（最高 {vt.get('tf_best', float('nan')):.1%}）・全結合 {vt.get('mlp', float('nan')):.1%}\\n" if vt else '')
        + status_text())
write_status('完了', text)
notify(f'{RUN} 完了（Kaggle・Transformer）', text, ['white_check_mark'])
"""),
]

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}, "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True,
                                                                  "isGpuEnabled": True, "language": "python", "sourceType": "notebook"}},
      "nbformat": 4, "nbformat_minor": 4}
out = HERE / "stage5_kaggle.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(out)

kdir = HERE / "kaggle"
kdir.mkdir(exist_ok=True)
(kdir / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{args.kaggle_user}/{args.slug}", "title": args.slug, "code_file": "../stage5_kaggle.ipynb", "language": "python",
    "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
    "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1) + "\n", encoding="utf-8")
print(kdir / "kernel-metadata.json")
