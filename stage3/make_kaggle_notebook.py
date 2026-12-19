"""stage3_kaggle.ipynb（Kaggle Notebook 版の段階3）と、Kaggle API で起動するための kaggle/kernel-metadata.json を作る。
スクリプト本体は埋め込むので、スクリプトを直したらこれを実行し直す。

    python -B stage3/make_kaggle_notebook.py [--ntfy-topic swb-ppo-xxxx] [--kaggle-user NAME]

Colab 版（make_notebook.py）との違い:
- Drive の代わりに、チェックポイントは Kaggle Dataset（CKPT_DATASET）に置く。Kaggle Secret の KAGGLE_API_TOKEN があれば
  始めに最新版をダウンロードし、終わりに新しいバージョンとして上げるので、毎回「保存して実行」だけで続きから回る。
  トークンが無ければ、ノートブックに付けた入力（/kaggle/input）から探して始め、結果は /kaggle/working（バージョンの出力）に残す。
- セッション上限（GPU 12 時間、TPU 9 時間）から学習時間を自動で決める。同時対戦数は CPU コア数から決める（4 コアで 4,096）。
- 進み具合を ntfy.sh でスマホに通知する（NOTIFY_MINUTES ごと、開始・終了・失敗時）。
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

ap = argparse.ArgumentParser()
ap.add_argument("--ntfy-topic", default="swb-ppo-p2yfusaf62cz")
ap.add_argument("--kaggle-user", default="YOUR_KAGGLE_NAME")
ap.add_argument("--slug", default="swb-ppo-selfplay")
args = ap.parse_args()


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
RUN = 'nm_v1'                # 学習の名前。Colab 版と同じ名前なら、Colab の続きから
MY_DECK = 'Nightmare-Champ'  # 自分のデッキ（opponent_decks.json の agent 名か nemesis）
CKPT_DATASET = ''            # チェックポイントを置く Kaggle Dataset（'ユーザー名/swb-ppo' の形）。Secret の KAGGLE_API_TOKEN があれば、始めに最新版を読み、終わりに新しいバージョンを上げる
TRAIN_MINUTES = 0            # 学習時間（分）。0 = セッション上限から自動（GPU 12 時間なら約 10 時間半）
ENVS = 0                     # 同時対戦数。0 = CPU コア数から自動（4 コアで 4,096、12 コア以上で 8,192）
LEARN = 'both'               # 'both' = 両方の席を学習（いろいろなデッキを覚える） / 'mine' = 自分のデッキだけ（特化）
BC_INIT = ''                 # 空なら入力の中から BC の best.pt を探す（続きがあれば使わない）
EVAL_PAIRS = 21              # 最後の評価の対局数（先後入れ替えで 2 倍、21 デッキに 1 ペアずつ）。4 コアで 10 分ほど
NTFY_TOPIC = '__NTFY__'  # スマホ通知の宛先（ntfy アプリでこの名前を購読）。'' で通知なし
NOTIFY_MINUTES = 60          # 途中経過を通知する間隔（分）
"""

cells = [
    md("""
# 段階3：PPO 自己対戦（Kaggle 版）

Colab 版（`stage3_colab.ipynb`）と同じ学習を Kaggle Notebook で回します。**右の Settings で Accelerator を「GPU T4 x2」、Internet を On** にして、
右上の **「Save Version」→「Save & Run All (Commit)」** を押せば、ブラウザを閉じても最後まで回ります（Colab と違ってタブを開いておく必要はありません）。

- 始め方：Dataset（`CKPT_DATASET`）か、右の「Add Input」で付けた入力の中から、前回の続き（`last.pt`）を探します。無ければ BC の `best.pt` から始めます。
- 学習時間はセッション上限（GPU は 1 回 12 時間）から自動で決め、終わる 45 分前に止めて評価と保存をします。GPU は週 30 時間なので、1 週間に 2 回半ほど回せます。
- 結果はこのバージョンの出力（Output）の `ppo/<RUN>/` に残ります。Secret の `KAGGLE_API_TOKEN` と `CKPT_DATASET` があれば、Dataset にも新しいバージョンとして上げるので、**次回はもう一度「Save & Run All」を押すだけで続きから**です。
- 進み具合は **スマホの ntfy アプリ**に届きます（`NTFY_TOPIC` を購読。アプリが無くても `https://ntfy.sh/<NTFY_TOPIC>` をブラウザで開けば見られます）。

**見るところ**：通知の「局/秒」（4 コアなので 400〜600 の見込み）と「定点評価」（BC・少し前の自分・ランダムへの勝率）。
"""),
    code(SETTINGS.replace("__NTFY__", args.ntfy_topic)),
    code("""
# 1. マシンの確認と、場所・学習時間・同時対戦数を決める
import os, glob, json, shutil, subprocess, sys, threading, urllib.request
from pathlib import Path
KROOT = Path(os.environ.get('KAGGLE_ROOT', '/kaggle'))   # 手元で試すときだけ変える
INP, WORK = KROOT / 'input', KROOT / 'working'
SRC = Path('/tmp/swb'); SRC.mkdir(parents=True, exist_ok=True)
RUN_DIR, LOGS, RESULTS = WORK / 'ppo' / RUN, WORK / 'ppo' / 'logs', WORK / 'results'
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
    ENVS = min(8192, max(2048, CORES * 1024))
BATCH = os.environ.get('KAGGLE_KERNEL_RUN_TYPE', '')
print(f'CPU {CORES} コア｜GPU {GPU or "なし"}{"｜TPU" if TPU else ""}｜学習 {TRAIN_MINUTES} 分｜同時対戦 {ENVS:,}｜実行の種類 {BATCH or "不明"}')
!free -g | head -2
if BATCH == 'Interactive':
    print('※ いまは対話セッションです。ブラウザを閉じると止まるので、長く回すときは「Save Version → Save & Run All」で実行してください')
if not GPU and not TPU:
    print('※ GPU がありません。右の Settings → Accelerator で「GPU T4 x2」を選ぶと推論が速くなります')
"""),
    code("""
# 2. スマホ通知（ntfy.sh）と状態ファイル。学習中は裏で NOTIFY_MINUTES ごとに途中経過を送る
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
    hist = read_jsonl(RUN_DIR / 'history.jsonl', last=400)
    evals = read_jsonl(RUN_DIR / 'eval.jsonl', last=1)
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
    return '\\n'.join(lines)

def write_status(state, text):
    (WORK / 'status.txt').write_text(f'{time.strftime("%Y-%m-%d %H:%M")} UTC｜{RUN}｜{state}\\n{text}\\n')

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
"""),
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
# 4. 開始点を探して、作業フォルダ（Output）に用意する。優先順: last.pt（完全な続き）> policy_latest.pt（PPO の途中の方策）> BC の best.pt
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
warm, warm_upd = None, max(have, full_upd)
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

resume = (RUN_DIR / 'last.pt').exists()
if not resume and not INIT:
    if not BC_INIT:
        c = find('best.pt')
        print('見つけた best.pt:', [str(p) for p in c])
        BC_INIT = str(c[0]) if c else ''
    if not BC_INIT:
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
    code("%%writefile /tmp/swb/opponent_decks.json\n" + (ROOT / "data" / "opponent_decks.json").read_text(encoding="utf-8")),
    embed(ROOT / "stage2" / "train_bc.py"),
    embed(HERE / "train_ppo.py"),
    embed(HERE / "eval_ppo.py"),
    md("## A. PPO 学習（`TRAIN_MINUTES` 分）"),
    code("""
def run_logged(cmd, log):
    print('$', ' '.join(cmd), flush=True)
    with open(log, 'a') as lf, subprocess.Popen(cmd, cwd=SRC, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as p:
        for line in p.stdout:
            if 'Warning' in line:
                continue
            print(line, end='', flush=True); lf.write(line); lf.flush()
    return p.returncode

train_minutes = int(LIMIT_MIN - RESERVE_MIN - (time.time() - T0) / 60) if AUTO_MINUTES else TRAIN_MINUTES  # 自動なら準備にかかった時間を差し引く
train_minutes = max(5, train_minutes)
deadline = time.time() + train_minutes * 60
start_upd = load(RUN_DIR / 'last.pt').get('update', 0) if resume else load(INIT).get('update', 0)
notify(f'{RUN} 開始', f"{'続きから（更新 ' + format(start_upd, ',') + ' 回）' if start_upd else 'BC から'}｜学習 {hm(train_minutes * 60)}｜"
       f"CPU {CORES} コア・{GPU or 'GPU なし'}｜同時対戦 {ENVS:,}", ['rocket'])
cmd = [sys.executable, '-B', 'train_ppo.py', '--core', str(CORE), '--ckpt', str(RUN_DIR), '--decks', str(SRC / 'opponent_decks.json'),
       '--my-deck', MY_DECK, '--envs', str(ENVS), '--threads', str(CORES), '--learn', LEARN, '--max-minutes', str(train_minutes), '--log-every', '50']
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
path = RESULTS / f'stage3_{RUN}_{STAMP}.json'
json.dump({'summary': summary, 'eval': ev, 'evals': evals}, open(path, 'w'), indent=2, ensure_ascii=False)
print(path); print(json.dumps(summary, indent=1, ensure_ascii=False))

saved = 'Output のみ'
if API and CKPT_DATASET:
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
        + (f"探索 Bot に: PPO {vt.get('ppo_latest', float('nan')):.1%}・BC {vt.get('bc', float('nan')):.1%}\\n" if vt else '')
        + status_text())
write_status('完了', text)
notify(f'{RUN} 完了', text, ['white_check_mark'])
"""),
]

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}, "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True,
                                                                  "isGpuEnabled": True, "language": "python", "sourceType": "notebook"}},
      "nbformat": 4, "nbformat_minor": 4}
out = HERE / "stage3_kaggle.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(out)

# Kaggle API で push（起動）するときの設定。kaggle kernels push -p stage3/kaggle
kdir = HERE / "kaggle"
kdir.mkdir(exist_ok=True)
(kdir / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{args.kaggle_user}/{args.slug}", "title": args.slug, "code_file": "../stage3_kaggle.ipynb", "language": "python",
    "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
    "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1) + "\n", encoding="utf-8")
print(kdir / "kernel-metadata.json")
