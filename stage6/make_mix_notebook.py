"""stage6_mix_colab.ipynb を作る（ナイトメア特化版・ビショップ版・全クラス版を蒸留で 1 つにまとめる、L4 で約 2 時間）。

    python -B stage6/make_mix_notebook.py

スクリプト本体は埋め込むので、スクリプトを直したらこれを実行し直す。マシンの確認・Drive・swb-core・デッキのセルは make_allclass_notebook.py と同じ流儀。
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "stage3"))
from notebook_common import NOTIFY_CELL  # noqa: E402

NTFY_TOPIC = "swb-ppo-p2yfusaf62cz"  # 段階3〜6と同じ宛先


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


def embed(path: Path, name: str | None = None):
    return code(f"%%writefile /content/{name or path.name}\n" + path.read_text(encoding="utf-8"))


cells = [
    md("""
# 段階6（まとめ）：3 つのモデルを 1 つのジェネラリストにまとめる（L4・約 2 時間）

**L4 GPU ランタイム**で「ランタイム → すべてのセルを実行」を押すだけです。

**先に 1 つだけ準備**：ビショップ版の ONNX（Kaggle の Output `ppo/fc_bishop_v1/ppo_policy.onnx`）を Drive の `swb/models/ppo_fc_bishop_v1.onnx` に置いてください。
置き忘れても、5 番のセルでファイルを選ぶボタンが出るので、そこで渡せます。ほかの 2 つは Drive にあるものを自動で使います。

**やること**：局面ごとに、その手番の人のクラスが得意なモデルを手本にして、1 つのモデルに打ち方と価値を教え込みます。

| 手番の人 | 手本 |
| --- | --- |
| ナイトメア | ナイトメア特化版（`ppo/fc_focus_nmbi`） |
| ビショップ | ビショップ版 |
| ほかの 5 クラス | 全クラス版（`ppo/fc_allclass_v1`） |

自分がナイトメアでも、相手（エルフなど）の手番は全クラス版が手本になるので、「相手の読みは全クラス版」も 1 つのモデルに入ります。

**できるもの**（Drive `swb/ppo/mix_v1/`、ほかの学習には触りません）：`ppo_policy.onnx`（ランクマの Bot 用）と `policy_latest.pt`（追加学習の土台用）。
切れても「すべてのセルを実行」をもう一度押せば続きから学習します。最後に、まとめたモデルが元の 3 つ（切り替え版）に負けていないかをクラスごとに測って通知します。

**見るところ**：ログの「手本と一致」が上がり、「価値のずれ」が下がっていけば順調です。
"""),
    code("""
# 設定（必要なら変えてから「すべてのセルを実行」）
import time; T0 = time.time()
MIX_RUN = 'mix_v1'        # まとめたモデルの名前（Drive の ppo/ の下）。同じ名前なら続きから。手本を変えたら名前も変えること
BISHOP = ''               # ビショップ版の置き場所（.onnx か .pt）。空なら swb/models/*bishop*.onnx → ppo/fc_bishop_v1/ の順に探し、無ければファイルを選ぶボタンを出す
NIGHTMARE = ''            # ナイトメア特化版。空なら ppo/fc_focus_nmbi/policy_latest.pt → models/ppo_fcplus_focus_u88114.onnx
ALLCLASS = ''             # 全クラス版。空なら ppo/fc_allclass_v1/policy_latest.pt → models/ppo_fc_allclass_v1.onnx
TRAIN_MINUTES = 75        # 学習時間（続きからの分も合わせて）
MY_SHARE = '5:0.3,6:0.3'  # 自分の席のクラスの割合（ナイトメア 3 割・ビショップ 3 割、残り 4 割をほかの 5 クラスで等分）
ENVS = 8192               # 同時対戦数
MY_TOP, OPP_TOP = 3, 20   # 自分の席・相手の席に使う、クラスごとのレート上位のデッキ数（ナイトメアとビショップは、半分をランクマで使う 40 枚にする）
REFRESH_DECKS = True      # 始めに SV AiRENA からデッキを取り直す
MY_AGENTS = 'swbai'
EVAL_GAMES = 4096         # 最後の評価（モデル単体）の、クラスごとの局数
SEARCH_PAIRS = 63         # 最後の評価（探索＋価値）の、ナイトメアとビショップの対局数（先後入れ替えで 2 倍）。ほかのクラスは 1/3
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
    raise SystemExit(f'CPU が {os.cpu_count()} コアしかありません。「ランタイム → ランタイムのタイプを変更」で L4 か A100 を選び直してください')
try:
    GPU_GB = int(subprocess.run(['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split()[0]) / 1024
except Exception:
    raise SystemExit('GPU がありません。「ランタイム → ランタイムのタイプを変更」で L4 か A100 を選んでください')
print(f'GPU {GPU_GB:.0f} GB・CPU {os.cpu_count()} コア')
"""),
    code("""
# 2. Google Drive をつなぐ
from google.colab import drive
drive.mount('/content/drive')
import glob, shutil
SWB = '/content/drive/MyDrive/swb'
MIX_DIR, LOGS = f'{SWB}/ppo/{MIX_RUN}', f'{SWB}/stage6/logs'
for d in (f'{SWB}/wheels', f'{SWB}/results', f'{SWB}/models', MIX_DIR, LOGS, '/content/teachers'):
    os.makedirs(d, exist_ok=True)
STAMP = time.strftime('%Y%m%d_%H%M')
RUN, RUN_DIR = MIX_RUN, MIX_DIR   # 通知のセルが使う
STATUS_FILE, SRC = f'{LOGS}/{MIX_RUN}_status.txt', '/content'
"""),
    code("# 2b. " + NOTIFY_CELL.strip("\n") + """

def status_text(train_start=None, deadline=None):   # 蒸留の記録に合わせて置き換え
    hist = read_jsonl(Path(RUN_DIR) / 'history.jsonl', last=1)
    lines = [f'経過 {hm(time.time() - T0)}' + (f'・学習の残り {hm(deadline - time.time())}' if deadline else '')]
    if hist:
        h = hist[-1]
        lines.append(f"更新 {h['update']:,} 回・{h['games'] / 1e6:.2f}M 局｜手本と一致 {h['agree']:.1%}・KL {h['kl']:.3f}・価値のずれ {h['value_rmse']:.3f}")
        lines.append('・'.join(f"{k} {v['agree']:.0%}" for k, v in h['by_class'].items()))
    return '\\n'.join(lines)
"""),
    code("""
# 3. swb-core を固定コミットで取得（2.1.0-rc.3、段階0〜6と同じ）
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
# 5. 手本の 3 つを探して /content/teachers に写す
import torch
def first(paths):
    return next((p for p in paths if p and os.path.exists(p)), '')

if not BISHOP:
    BISHOP = first(sorted((p for p in glob.glob(f'{SWB}/models/*.onnx') if 'bishop' in p.lower()), key=os.path.getmtime, reverse=True)
                   + [f'{SWB}/ppo/fc_bishop_v1/policy_latest.pt', f'{SWB}/ppo/fc_bishop_v1/ppo_policy.onnx'])
if not BISHOP:
    print('ビショップ版が Drive にありません。Kaggle の Output にある ppo/fc_bishop_v1/ppo_policy.onnx を下のボタンで選んでください')
    from google.colab import files
    up = files.upload()
    name = next((n for n in up if n.endswith('.onnx')), None)
    if name is None:
        raise SystemExit('ビショップ版の .onnx が渡されなかったので止めました')
    BISHOP = f'{SWB}/models/ppo_fc_bishop_v1.onnx'
    open(BISHOP, 'wb').write(up[name])   # Drive に残すので、続きからのときは選び直さなくてよい
NIGHTMARE = NIGHTMARE or first([f'{SWB}/ppo/fc_focus_nmbi/policy_latest.pt', f'{SWB}/models/ppo_fcplus_focus_u88114.onnx'])
ALLCLASS = ALLCLASS or first([f'{SWB}/ppo/fc_allclass_v1/policy_latest.pt', f'{SWB}/models/ppo_fc_allclass_v1.onnx'])
import hashlib
teachers = {}
for key, label, src in (('nightmare', 'ナイトメア特化版', NIGHTMARE), ('bishop', 'ビショップ版', BISHOP), ('allclass', '全クラス版', ALLCLASS)):
    if not src or not os.path.exists(src):
        raise SystemExit(f'{label} が見つかりません（{src or "Drive の ppo/ と models/ を探しました"}）。上の設定に置き場所を書いてください')
    upd = torch.load(src, map_location='cpu', weights_only=False).get('update') if src.endswith('.pt') else None
    tag = f'u{upd}' if upd else hashlib.md5(open(src, 'rb').read()).hexdigest()[:8]   # 途中で手本が変わったら続きから始めないための目印
    dst = f'/content/teachers/{key}_{tag}{os.path.splitext(src)[1]}'
    shutil.copyfile(src, dst); teachers[key] = dst
    print(f'{label}: {src}' + (f'（更新 {upd:,}）' if upd else ''))
TEACHERS = f"5={teachers['nightmare']},6={teachers['bishop']},*={teachers['allclass']}"
resume = os.path.exists(f'{MIX_DIR}/last.pt')
print('学習:', '続きから ' + MIX_DIR if resume else '新しく ' + MIX_DIR)
"""),
    md("## スクリプト（実行するとファイルに書き出されるだけです）"),
    code("%%writefile /content/opponent_decks.json\n" + (ROOT / "data" / "opponent_decks.json").read_text(encoding="utf-8")),
    code("%%writefile /content/train_decks.json\n" + (ROOT / "data" / "train_decks_all.json").read_text(encoding="utf-8")),
    code("%%writefile /content/main_decks.json\n" + (ROOT / "data" / "main_decks.json").read_text(encoding="utf-8")),
    code("%%writefile /content/cards.json\n" + (ROOT / "data" / "cards.json").read_text(encoding="utf-8")),
    embed(ROOT / "stage5" / "make_ranked_decks.py"),
    embed(HERE / "make_allclass_decks.py"),
    embed(ROOT / "stage2" / "train_bc.py"),
    embed(HERE / "plus.py"),
    embed(ROOT / "stage3" / "train_ppo.py"),
    embed(ROOT / "stage4" / "exit_common.py"),
    embed(ROOT / "stage4" / "eval_exit.py"),
    embed(HERE / "distill_mix.py"),
    code("""
# 学習に使うデッキ。ランキングを取り直し（失敗したら埋め込みの一覧）、自分の席・相手の席に分ける
import json
if REFRESH_DECKS:
    rc = subprocess.run([sys.executable, '-B', 'make_ranked_decks.py', '--agents', MY_AGENTS, '--base', 'opponent_decks.json',
                         '--cards', 'cards.json', '--leaderboard-top', '5000', '--out', 'train_decks_new.json'], cwd='/content').returncode
    if rc == 0:
        os.replace('/content/train_decks_new.json', '/content/train_decks.json')
    else:
        print('取り直せなかったので、埋め込みの一覧を使います')
r = subprocess.run([sys.executable, '-B', 'make_allclass_decks.py', '--decks', 'train_decks.json', '--my-top', str(MY_TOP), '--opp-top', str(OPP_TOP),
                    '--out', 'opp_decks_mix.json', '--my-out', 'my_decks_mix.json', '--eval-me-out', 'eval_top1.json'], cwd='/content')
if r.returncode != 0:
    raise SystemExit('デッキ一覧を分けられませんでした（上のエラーを見てください）')
CLASS_BOOST = json.load(open('/content/opp_decks_mix.json'))['class_boost']
main = json.load(open('/content/main_decks.json'))['decks']   # 評価: ナイトメアとビショップはランクマで使う 40 枚、ほかはレート 1 位
EVAL = main + [d for d in json.load(open('/content/eval_top1.json'))['decks'] if d['class_id'] not in {m['class_id'] for m in main}]
json.dump({'decks': EVAL}, open('/content/eval_mix.json', 'w'), ensure_ascii=False)
print('評価で持たせるデッキ:', '、'.join(f"{d['class_name']} {d['agent']}" for d in EVAL))
"""),
    md("## A. 蒸留（`TRAIN_MINUTES` 分）と、モデル単体でのクラスごとの比べ合い（数分）"),
    code("""
cmd = [sys.executable, '-B', 'distill_mix.py', '--core', '/content/swb-core', '--ckpt', MIX_DIR, '--teachers', TEACHERS,
       '--decks', 'opp_decks_mix.json', '--my-decks', 'my_decks_mix.json', '--main-decks', 'main_decks.json', '--my-share', MY_SHARE,
       '--class-boost', CLASS_BOOST, '--envs', str(ENVS), '--max-minutes', str(TRAIN_MINUTES), '--eval-decks', 'eval_mix.json',
       '--eval-games', str(EVAL_GAMES), '--log-every', '50']

def run_bg(cmd, log):
    print('$', ' '.join(cmd), flush=True)
    with open(log, 'a') as lf, subprocess.Popen(cmd, cwd=SRC, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                                env=dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')) as p:
        for line in p.stdout:
            if 'Warning' in line or 'warn(' in line:
                continue
            print(line, end='', flush=True); lf.write(line); lf.flush()
    return p.returncode

notify(f'{MIX_RUN} 開始（Colab）', f"{'続きから' if resume else '新しく'}｜3 モデルを 1 つに｜学習 {hm(TRAIN_MINUTES * 60)}｜{torch.cuda.get_device_name(0)}", ['rocket'])
with Reporter(time.time() + TRAIN_MINUTES * 60):
    rc = run_bg(cmd, f'{LOGS}/{MIX_RUN}_train_{STAMP}.log')
if rc != 0:
    write_status('学習が失敗', status_text())
    notify(f'{MIX_RUN} 学習が止まりました（Colab）', f'終了コード {rc}。ログ: stage6/logs/\\n' + status_text(), ['warning'])
"""),
    md("## B. ランクマの Bot と同じ打ち方（探索 2/8＋モデルの価値）での比べ合い（約 30 分）。相手は探索だけの Bot"),
    code("""
search = {}   # クラス → {'mix': 勝率, 'teacher': 勝率}
t_eval = time.time()
if rc == 0:
    for ci, d in enumerate(EVAL):
        row = search.setdefault(d['class_name'], {'deck': d['agent']})
        key = {5: 'nightmare', 6: 'bishop'}.get(d['class_id'], 'allclass')
        pairs = SEARCH_PAIRS if key != 'allclass' else max(1, SEARCH_PAIRS // 3)
        write_status('評価中', f"{d['class_name']}（{ci + 1}/{len(EVAL)}）")
        for k, p in (('mix', f'{MIX_DIR}/policy_latest.pt'), ('teacher', teachers[key])):
            out = f'/content/search_{ci}_{k}.json'
            subprocess.run([sys.executable, '-B', 'eval_exit.py', '--core', '/content/swb-core', '--a', p, '--b', 'teacher', '--my-deck', d['agent'],
                            '--my-deck-file', 'eval_mix.json', '--decks', 'opponent_decks.json', '--pairs', str(pairs), '--out', out], cwd=SRC)
            if os.path.exists(out):
                r = json.load(open(out)); row[k], row[k + '_se'] = r['win_rate'], r['stderr']
        print(row, flush=True)
print(f'評価 {hm(time.time() - t_eval)}')
"""),
    code("""
# 結果をまとめて Drive に保存し、表示（この出力を貼って返してください）。ランクマ用の ONNX も results/ に写す。そのあとランタイムを切る
try:
    if rc != 0:
        raise RuntimeError('学習が止まっているので、まとめを飛ばしました')
    f = lambda x: f'{x:.0%}' if isinstance(x, (int, float)) else '-'
    single = {v['class_id']: v for v in json.load(open(f'{MIX_DIR}/eval_by_class.json')).values()}
    lines = ['クラス｜単体 まとめ/元｜探索＋価値 まとめ/元']
    for d in EVAL:
        s, q = single.get(d['class_id'], {}), search.get(d['class_name'], {})
        lines.append(f"{d['class_name']}｜{f(s.get('mix'))}/{f(s.get('teacher'))}｜{f(q.get('mix'))}/{f(q.get('teacher'))}")
    diff = sum(v['diff'] for v in single.values()) / len(single)
    lines.append(f'単体の平均の差（まとめ − 元の 3 つの切り替え）: {diff:+.1%}')
    table = '\\n'.join(lines)
    h = (read_jsonl(f'{MIX_DIR}/history.jsonl', last=1) or [{}])[-1]
    dst = f"{SWB}/results/stage6_{MIX_RUN}_{STAMP}.onnx"
    shutil.copyfile(f'{MIX_DIR}/ppo_policy.onnx', dst)
    summary = {'stamp': STAMP, 'run': MIX_RUN, 'teachers': {'nightmare': NIGHTMARE, 'bishop': BISHOP, 'allclass': ALLCLASS}, 'train': h,
               'single': single, 'search': search, 'mean_diff_single': round(diff, 4), 'onnx': dst}
    path = f'{SWB}/results/stage6_{MIX_RUN}_{STAMP}.json'
    json.dump(summary, open(path, 'w'), indent=2, ensure_ascii=False)
    print(path); print(table); print(json.dumps(summary, indent=1, ensure_ascii=False))
    write_status('完了', table + '\\n' + status_text())
    notify(f'{MIX_RUN} 完了（Colab）', table + '\\n' + status_text(), ['white_check_mark'])
except Exception as e:
    notify(f'{MIX_RUN} まとめで失敗（Colab）', f'{type(e).__name__}: {e}\\n' + status_text(), ['warning'])
    raise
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
out = HERE / "stage6_mix_colab.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(out)
