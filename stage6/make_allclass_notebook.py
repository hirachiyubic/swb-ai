"""stage6_allclass_colab.ipynb を作る（1 つのモデルで全クラスを使えるようにする、L4 で約 7 時間）。

    python -B stage6/make_allclass_notebook.py

スクリプト本体は埋め込むので、スクリプトを直したらこれを実行し直す。中身は stage6_colab.ipynb（全結合だけ）と同じで、違うのは次のところ。
- 自分の席: SV AiRENA のレート上位の公開デッキから、7 クラスそれぞれ上位 MY_TOP 個。1 局ごとにクラス均等で引く（train_ppo.py --my-decks）。
- 相手の席: 7 クラスそれぞれ上位 OPP_TOP 個を、クラス均等に（make_allclass_decks.py が出す class_boost）。
- 最後の評価: クラスごとにレート 1 位のデッキを持たせ、探索 Bot（2/8）相手に「モデル単体」と「探索＋モデルの価値」で、新しいモデルと始めたモデルを比べる。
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
# 段階6（全クラス）：1 つのモデルで全クラスを使えるようにする（L4・約 7 時間）

**L4 GPU ランタイム**を選び、「ランタイム → すべてのセルを実行」を押すだけです（A100 でも動きます）。

- **始める場所**：いまの全結合（Drive `ppo/fc_plus_v1/policy_latest.pt` = u77352 系。無ければ `models/ppo_fcplus_u77352.onnx`）。
- **自分の席**：SV AiRENA のランキングに載っているデッキを始めに取り直し、**7 クラスそれぞれレート上位 `MY_TOP`（3）個**を、1 局ごとにクラス均等で持たせます。
- **相手の席**：7 クラスそれぞれレート上位 `OPP_TOP`（20）個を、クラス均等に当てます。自己対戦では両方の席の手を学ぶ（`LEARN = 'both'`）ので、相手側のデッキの使い方も覚えます。
- **部品**は段階6と同じ（隠れた情報を見る価値ネット・公開の価値ヘッドへの蒸留・脅威の予測・UPGO・PFSP）。
- **保存先**は Drive `swb/ppo/fc_allclass_v1/`。ほかの学習（`fc_plus_v1`・`fc_focus_nmbi`、Kaggle のビショップ）には触りません。切れても「すべてのセルを実行」をもう一度押せば続きから学習します。

`TRAIN_MINUTES`（6 時間 20 分）たったら保存して止まり、最後に**クラスごとの強さ**を測ります（30〜40 分）：
各クラスのレート 1 位のデッキを持たせ、探索 Bot（2/8）を相手に、21 デッキ × 先後で、**モデル単体**と**探索＋モデルの価値**（ランクマの Bot と同じ打ち方）を、
新しいモデルと始めたモデル（u77352 系）で比べます。結果は表にして通知し、Drive `swb/results/` に JSON とランクマ用の ONNX を残してから、ランタイムを自動で切ります。

**見るところ**：ログの「価値の説明率 ○（公開 ○）」。どちらも上がっていけば順調です。始めの 30 更新は価値ネットだけを学び、方策は動きません。

**注意**：Colab はタブを閉じたり PC がスリープしたりすると止まります。タブを開いたまま出かけてください。
"""),
    code("""
# 設定（必要なら変えてから「すべてのセルを実行」）
import time; T0 = time.time()
FC_RUN = 'fc_allclass_v1'  # 学習の名前（Drive の ppo/ の下）。同じ名前なら続きから。ほかの学習と同じ名前にしないこと
FC_INIT = ''              # 始める場所。空なら ppo/fc_plus_v1/policy_latest.pt → models/ppo_fcplus_u77352.onnx の順に探す（.pt も .onnx も可）
TRAIN_MINUTES = 380       # 学習時間（6 時間 20 分）。このあとの評価（30〜40 分）と合わせて約 7 時間
FC_ENVS = 8192            # 同時対戦数
MY_TOP = 3                # 自分の席に使う、クラスごとのレート上位のデッキ数（7 クラス × 3 = 21 デッキ）
OPP_TOP = 20              # 相手の席に使う、クラスごとのレート上位のデッキ数（0 = 全部）
OPP_BOOST = ''            # 相手のクラスの倍率（均等にしたあとに掛ける）。例 '5:1.5,1:1.5'。'' で 7 クラス均等
LEARN = 'both'            # 自己対戦で学ぶ席（both = 両方 / mine = 自分の席だけ）
PLUS = dict(oracle_critic=1, value_distill=0.5, critic_warmup=30, threat_aux=0.1, upgo=0.5, pfsp=2.0)  # 段階6の部品。0 で切れる
REFRESH_DECKS = True      # 始めに SV AiRENA からデッキを取り直す（ランキングに載っている全エージェント＋ランクマで当たった相手）
MY_AGENTS = 'swbai'
EVAL_PAIRS = 21           # 最後の評価（モデル単体）の、クラスごとの対局数（先後入れ替えで 2 倍、21 デッキに 1 ペアずつ）
SEARCH_PAIRS = 21         # 最後の評価（探索＋価値）の、クラスごとの対局数（同じく 2 倍）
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
FC_DIR, LOGS = f'{SWB}/ppo/{FC_RUN}', f'{SWB}/stage6/logs'
for d in (f'{SWB}/wheels', f'{SWB}/results', FC_DIR, LOGS):
    os.makedirs(d, exist_ok=True)
STAMP = time.strftime('%Y%m%d_%H%M')
RUN, RUN_DIR = FC_RUN, FC_DIR   # 通知のセルが使う
STATUS_FILE, SRC = f'{LOGS}/{FC_RUN}_status.txt', '/content'
"""),
    code("# 2b. " + NOTIFY_CELL.strip("\n")),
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
# 5. 始める場所を決める（続きがあれば続きから。始める場所は最後の評価の比べる相手にも使う）
import torch
def load(p):
    return torch.load(p, map_location='cpu', weights_only=False)

def onnx_to_pt(src, dst):   # 全結合の ONNX（BCNet）から重みを戻す
    import onnx, onnx.numpy_helper as nh
    w = {i.name: torch.from_numpy(nh.to_array(i).copy()) for i in onnx.load(str(src)).graph.initializer}
    upd = int(''.join(c for c in os.path.basename(src).split('_u')[-1] if c.isdigit()) or 0)
    torch.save({'model': {k: w[k] for k in ('body.0.weight', 'body.0.bias', 'body.2.weight', 'body.2.bias', 'policy.weight', 'policy.bias', 'value.weight', 'value.bias')},
                'args': {'hidden': w['body.0.weight'].shape[0], 'hidden2': w['body.2.weight'].shape[0]}, 'update': upd, 'source': str(src)}, dst)

fc_resume = os.path.exists(f'{FC_DIR}/last.pt')
if not FC_INIT:
    cands = [f'{SWB}/ppo/fc_plus_v1/policy_latest.pt', f'{SWB}/models/ppo_fcplus_u77352.onnx'] + sorted(glob.glob(f'{SWB}/results/stage6_fc_u77352_*.onnx'))
    FC_INIT = next((p for p in cands if os.path.exists(p)), '')
if FC_INIT.endswith('.onnx') and os.path.exists(FC_INIT):
    onnx_to_pt(FC_INIT, '/content/fc_init.pt'); print('ONNX から重みを戻しました:', FC_INIT); FC_INIT = '/content/fc_init.pt'
if not os.path.exists(FC_INIT):
    if fc_resume and os.path.exists(f'{FC_DIR}/anchor.pt'):
        FC_INIT = f'{FC_DIR}/anchor.pt'   # 続きから。評価の比べる相手は始めたときに写した anchor.pt
    else:
        raise SystemExit('始める場所が見つかりません。プロジェクトの models/ppo_fcplus_u77352.onnx を Drive の swb/models/ に置くか、FC_INIT に置き場所を書いてください')
print(f"始める場所: {FC_INIT}（更新 {load(FC_INIT).get('update', 0):,} 回）")
print('学習:', '続きから ' + FC_DIR if fc_resume else '新しく ' + FC_DIR)
"""),
    md("## スクリプト（実行するとファイルに書き出されるだけです）"),
    code("%%writefile /content/opponent_decks.json\n" + (ROOT / "data" / "opponent_decks.json").read_text(encoding="utf-8")),
    code("%%writefile /content/train_decks.json\n" + (ROOT / "data" / "train_decks_all.json").read_text(encoding="utf-8")),
    code("%%writefile /content/cards.json\n" + (ROOT / "data" / "cards.json").read_text(encoding="utf-8")),
    embed(ROOT / "stage5" / "make_ranked_decks.py"),
    embed(HERE / "make_allclass_decks.py"),
    embed(ROOT / "stage2" / "train_bc.py"),
    embed(HERE / "plus.py"),
    embed(ROOT / "stage3" / "train_ppo.py"),
    embed(ROOT / "stage3" / "eval_ppo.py"),
    embed(ROOT / "stage4" / "exit_common.py"),
    embed(ROOT / "stage4" / "eval_exit.py"),
    code("""
# 学習に使うデッキ。ランキングを取り直し（失敗したら埋め込みの一覧）、自分の席・相手の席・評価の 3 つに分ける
import json
if REFRESH_DECKS:
    rc = subprocess.run([sys.executable, '-B', 'make_ranked_decks.py', '--agents', MY_AGENTS, '--base', 'opponent_decks.json',
                         '--cards', 'cards.json', '--leaderboard-top', '5000', '--out', 'train_decks_new.json'], cwd='/content').returncode
    if rc == 0:
        os.replace('/content/train_decks_new.json', '/content/train_decks.json')
    else:
        print('取り直せなかったので、埋め込みの一覧を使います')
r = subprocess.run([sys.executable, '-B', 'make_allclass_decks.py', '--decks', 'train_decks.json', '--my-top', str(MY_TOP), '--opp-top', str(OPP_TOP),
                    '--boost', OPP_BOOST, '--out', 'opp_decks_allclass.json', '--my-out', 'my_decks_allclass.json', '--eval-me-out', 'eval_me_allclass.json'], cwd='/content')
if r.returncode != 0:
    raise SystemExit('デッキ一覧を分けられませんでした（上のエラーを見てください）')
CLASS_BOOST = json.load(open('/content/opp_decks_allclass.json'))['class_boost']
EVAL_ME = [(d['class_name'], d['agent']) for d in json.load(open('/content/eval_me_allclass.json'))['decks']]
for f in ('opp_decks_allclass.json', 'my_decks_allclass.json', 'eval_me_allclass.json'):
    shutil.copyfile(f'/content/{f}', f'{LOGS}/{FC_RUN}_{STAMP}_{f}')
print('評価で持たせるデッキ:', '、'.join(f'{c} {a}' for c, a in EVAL_ME))
"""),
    md("## A. 学習（`TRAIN_MINUTES` 分）"),
    code("""
plus_args = []
for k, v in PLUS.items():
    plus_args += ['--' + k.replace('_', '-'), str(v)]
fc_cmd = [sys.executable, '-B', 'train_ppo.py', '--core', '/content/swb-core', '--ckpt', FC_DIR,
          '--decks', '/content/opp_decks_allclass.json', '--my-decks', '/content/my_decks_allclass.json', '--deck-weighting', 'uniform',
          '--class-boost', CLASS_BOOST, '--learn', LEARN, '--envs', str(FC_ENVS), '--device', 'cuda', '--log-every', '50',
          '--max-minutes', str(TRAIN_MINUTES), '--torch-threads', '2', '--init', FC_INIT] + plus_args

def run_bg(cmd, log):
    print('$', ' '.join(cmd), flush=True)
    with open(log, 'a') as lf, subprocess.Popen(cmd, cwd=SRC, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                                env=dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')) as p:
        for line in p.stdout:
            if 'Warning' in line or 'warn(' in line or 'kaiming' in line:
                continue
            print(line, end='', flush=True); lf.write(line); lf.flush()
    return p.returncode

gpu = torch.cuda.get_device_name(0)
notify(f'{FC_RUN} 開始（Colab）', f"{'続きから' if fc_resume else '新しく'}｜全クラス（各クラス上位 {MY_TOP} 個）｜学習 {hm(TRAIN_MINUTES * 60)}｜CPU {os.cpu_count()} コア・{gpu}", ['rocket'])
with Reporter(time.time() + TRAIN_MINUTES * 60):
    rc = run_bg(fc_cmd, f'{LOGS}/{FC_RUN}_train_{STAMP}.log')
if rc != 0:   # 止めずに評価・保存・切断へ進む
    write_status('学習が失敗', status_text())
    notify(f'{FC_RUN} 学習が止まりました（Colab）', f'終了コード {rc}。ログ: stage6/logs/\\n' + status_text(), ['warning'])
"""),
    md("## B. クラスごとの強さ（各クラスのレート 1 位のデッキを持たせ、探索 Bot 2/8 を相手に 21 デッキ × 先後。新しいモデルと始めたモデルを比べる）"),
    code("""
cands = {'new': f'{FC_DIR}/policy_latest.pt', 'start': FC_INIT}
cands = {k: v for k, v in cands.items() if v and os.path.exists(v)}
inv = {v: k for k, v in cands.items()}
by_class = {}   # クラス → {'deck', 'model_new', 'model_start', 'search_new', 'search_start'}
t_eval = time.time()
for ci, (cls, agent) in enumerate(EVAL_ME):
    row = by_class.setdefault(cls, {'deck': agent})
    slug = f'c{ci}'
    write_status('評価中', f'{cls}（{ci + 1}/{len(EVAL_ME)}）・評価 {hm(time.time() - t_eval)}')
    # 1) モデル単体 対 探索 Bot
    out = f'/content/eval_{slug}.json'
    subprocess.run([sys.executable, '-B', 'eval_ppo.py', '--core', '/content/swb-core', '--model', ','.join(cands.values()), '--my-deck', agent,
                    '--my-deck-file', '/content/eval_me_allclass.json', '--decks', '/content/opponent_decks.json', '--pairs', str(EVAL_PAIRS),
                    '--opponents', 'teacher:2:8', '--out', out], cwd=SRC)
    if os.path.exists(out):
        for m, r in json.load(open(out))['models'].items():
            row[f'model_{inv.get(m, m)}'] = r['teacher:2:8']['win_rate']
    # 2) 探索＋モデルの価値 対 探索だけ（ランクマの Bot と同じ打ち方）
    for k, p in cands.items():
        out = f'/content/search_{slug}_{k}.json'
        subprocess.run([sys.executable, '-B', 'eval_exit.py', '--core', '/content/swb-core', '--a', p, '--b', 'teacher', '--my-deck', agent,
                        '--my-deck-file', '/content/eval_me_allclass.json', '--decks', '/content/opponent_decks.json', '--pairs', str(SEARCH_PAIRS),
                        '--out', out], cwd=SRC)
        if os.path.exists(out):
            row[f'search_{k}'] = json.load(open(out))['win_rate']
    print(f'{cls}: {row}', flush=True)
print(f'評価 {hm(time.time() - t_eval)}')
"""),
    code("""
# 結果をまとめて Drive に保存し、表示（この出力を貼って返してください）。ランクマ用の ONNX も results/ に写す。そのあとランタイムを切る
try:
    f = lambda x: f'{x:.0%}' if isinstance(x, (int, float)) else '-'
    lines = ['クラス（デッキ）｜単体 新/始め｜探索＋価値 新/始め']
    for cls, r in by_class.items():
        lines.append(f"{cls}（{r['deck']}）｜{f(r.get('model_new'))}/{f(r.get('model_start'))}｜{f(r.get('search_new'))}/{f(r.get('search_start'))}")
    avg = {}
    for k in ('model_new', 'model_start', 'search_new', 'search_start'):
        v = [r[k] for r in by_class.values() if k in r]
        avg[k] = round(sum(v) / len(v), 4) if v else None
    lines.append(f"平均｜{f(avg['model_new'])}/{f(avg['model_start'])}｜{f(avg['search_new'])}/{f(avg['search_start'])}")
    table = '\\n'.join(lines)
    h = read_jsonl(f'{FC_DIR}/history.jsonl', last=1)
    run = {}
    if h:
        h = h[-1]
        run = {'updates': h['update'], 'games': h['games'],
               **{k: round(h[k], 4) for k in ('ent', 'explained_var', 'explained_var_public', 'vf_oracle', 'threat', 'upgo') if k in h},
               'evals': [{'update': e['update'], 'vs_start': e['vs_bc']['win_rate']} for e in read_jsonl(f'{FC_DIR}/eval.jsonl', last=4)]}
    summary = {'stamp': STAMP, 'run': FC_RUN, 'start': FC_INIT, 'train': run, 'by_class': by_class, 'average': avg,
               'eval_pairs': EVAL_PAIRS, 'search_pairs': SEARCH_PAIRS, 'my_top': MY_TOP, 'opp_top': OPP_TOP}
    if os.path.exists(f'{FC_DIR}/ppo_policy.onnx'):
        dst = f"{SWB}/results/stage6_allclass_u{run.get('updates', 0)}_{STAMP}.onnx"
        shutil.copyfile(f'{FC_DIR}/ppo_policy.onnx', dst); summary['onnx'] = dst
    path = f'{SWB}/results/stage6_allclass_{STAMP}.json'
    json.dump(summary, open(path, 'w'), indent=2, ensure_ascii=False)
    print(path); print(table); print(json.dumps(summary, indent=1, ensure_ascii=False))
    text = table + '\\n' + status_text()
    write_status('完了', text)
    notify(f'{FC_RUN} 完了（Colab）', text, ['white_check_mark'])
except Exception as e:
    notify(f'{FC_RUN} まとめで失敗（Colab）', f'{type(e).__name__}: {e}\\n' + status_text(), ['warning'])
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
out = HERE / "stage6_allclass_colab.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(out)
