"""stage11_learn_set11_colab.ipynb を作る（いまの全クラスモデルに第11弾のカードを覚えさせる。L4 で約 3 時間 20 分）。

    python -B stage11/make_notebook.py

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
           "stage3/train_ppo.py", "stage11/make_decks.py", "stage11/gen_games.py", "stage11/imitate.py", "stage11/rule_arena.py", "stage11/export.py",
           "stage11/measure.py", "stage11/duel.py"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


def embed(name):
    return code(f"%%writefile /content/s11/{Path(name).name}\n" + (ROOT / name).read_text(encoding="utf-8"))


cells = [
    md("""
# 段階11：全クラスモデルに第11弾のカードを覚えさせる（L4・約 3 時間 20 分）

**始める前に**：`ppo_fc_allclass_v1.onnx` を Drive の `swb/models/` に置いてください（段階9で置いてあれば、そのままで構いません）。

**L4 GPU ランタイム**を選び、「ランタイム → すべてのセルを実行」を押すだけです（A100 でも動きます）。

1. **手本を見る（約 20 分）**：ルールBot同士の対局を作り、新カードの使い方をまねさせます。いままでのデッキの打ち方は、復習しながら残します。
2. **対戦して学ぶ・予選（`QUALIFY_MINUTES` × 2）**：第11弾の14デッキ、その数枚を替えたもの、いままでのデッキを混ぜて打ちます。相手は自分自身とルールBotです。
   「手本を見てから始める」と「いまのモデルのまま始める」を同じ時間ずつ試し、直接戦わせて、勝ったほうを選びます。手元の短い試しでは、どちらがよいか決めきれなかったためです。
3. **対戦して学ぶ・本番（`MAIN_MINUTES`）**：選ばれたほうを続けて鍛えます。
4. **確かめる（約 10 分）**：学習の前と後のモデルを、同じ条件でルールBotと戦わせます。学習の前と後のモデルも直接戦わせます。

保存先は Drive の `swb/ppo/set11_v1/` です。切れても、もう一度「すべてのセルを実行」を押せば続きから進みます。

**見どころ**：学習中の行の「ルールBotに 先攻 ○%・後攻 ○%」が上がっていけば、新カードを覚えています。
手本を見た直後は、始める前より弱くなるのがふつうです。そのあとの対戦で伸びます。

**注意**：Colab はタブを閉じたり PC がスリープしたりすると止まります。
"""),
    code("""
# 設定（必要なら変えてから「すべてのセルを実行」）
import time; T0 = time.time()
RUN_NAME = 'set11_v1'     # Drive の ppo/ の下。同じ名前なら続きから
QUALIFY_MINUTES = 25      # 予選：2 通りの始め方を、それぞれ試す時間
MAIN_MINUTES = 120        # 本番：勝ったほうを続けて鍛える時間
GAMES = 40000             # 手本にするルールBot同士の局数
ENVS = 8192               # 同時対戦数
RULE_FRAC = __RULE__          # そのうち、ルールBot が相手の割合
LR = 1e-4
MEASURE_GAMES = 12        # 評価で、デッキと相手の組ごとに打つ局数
PLUS = dict(oracle_critic=1, value_distill=0.5, critic_warmup=30, threat_aux=0.1, upgo=0.5)  # 段階6の部品
AUTO_DISCONNECT = True
NTFY_TOPIC = '__NTFY__'
NOTIFY_MINUTES = 60
""".replace("__NTFY__", NTFY_TOPIC).replace("__RULE__", "0.25")),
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
# 2. Google Drive をつなぎ、始めるモデルを確かめる（足りなければここで止まります）
from google.colab import drive
drive.mount('/content/drive')
import glob, hashlib, json, shutil
SWB = '/content/drive/MyDrive/swb'
RUN, RUN_DIR, LOGS, SRC = RUN_NAME, f'{SWB}/ppo/{RUN_NAME}', f'{SWB}/stage11/logs', '/content/s11'
for d in (RUN_DIR, LOGS, SRC, f'{SWB}/results', f'{SWB}/models'):
    os.makedirs(d, exist_ok=True)
STAMP = time.strftime('%Y%m%d_%H%M')
STATUS_FILE = f'{LOGS}/status.txt'
def find(name):   # swb/models/ か、MyDrive の直下
    for d in (f'{SWB}/models', '/content/drive/MyDrive', SWB):
        if os.path.exists(f'{d}/{name}'):
            return f'{d}/{name}'
    raise SystemExit(f'{name} が見つかりません。プロジェクトから落として、Drive の swb/models/ に置いてください')
BASE_ONNX = find('ppo_fc_allclass_v1.onnx'); print(BASE_ONNX)
"""),
    code("# 2b. " + NOTIFY_CELL.strip("\n")),
    md("## スクリプト（実行するとファイルに書き出されるだけです）"),
    code("%%writefile /content/s11/train_decks_all.json\n" + (ROOT / "data" / "train_decks_all.json").read_text(encoding="utf-8")),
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
        notify('段階11 が止まりました（Colab）', f'{script} が終了コード {p.returncode}。ログ: stage11/logs/', ['warning'])
        raise SystemExit(f'{script} が終了コード {p.returncode} で止まりました')

DECKS, OLD, BASE, IMITATED = f'{SRC}/set11_decks.json', f'{SRC}/old_decks.json', f'{SRC}/before.pt', f'{RUN_DIR}/imitated.pt'
run('make_decks.py', '--bundle', BUNDLE, '--old', 'train_decks_all.json', '--out', DECKS, '--old-out', OLD)
run('export.py', BASE_ONNX, BASE)
"""),
    md("## B. ルールBotの手本を見る"),
    code("""
if os.path.exists(IMITATED):
    print('手本の学習は済んでいます')
else:
    write_status('手本を作成中', '')
    run('gen_games.py', '--bundle', BUNDLE, '--decks', DECKS, '--games', GAMES, '--out', '/content/games')
    write_status('手本を学習中', '')
    run('imitate.py', '--core', CORE, '--init', BASE, '--games', '/content/games', '--old-decks', OLD, '--out', '/content/imitated.pt', '--threads', os.cpu_count())
    shutil.copyfile('/content/imitated.pt', IMITATED)
"""),
    md("## C. 対戦して学ぶ（予選 → 本番）"),
    code("""
TOP_DIR = f'{SWB}/ppo/{RUN_NAME}'
STARTS = {'手本を見てから': (f'{TOP_DIR}/imitated_first', IMITATED), 'いまのモデルのまま': (f'{TOP_DIR}/direct', BASE)}

def spent(d):   # これまでに学習した分数（切れたあとの続きで、残りの時間だけ回すため）
    return sum(r['rollout_s'] + r['update_s'] for r in read_jsonl(f'{d}/history.jsonl')) / 60

def train(name, minutes):   # 合計 minutes 分になるまで学習する
    global RUN, RUN_DIR
    d, init = STARTS[name]
    RUN, RUN_DIR = f'{RUN_NAME}（{name}）', d
    os.makedirs(d, exist_ok=True)
    left = minutes - spent(d)
    if left < 1 and os.path.exists(f'{d}/policy_latest.pt'):
        print(f'{name}：{minutes} 分までの学習は済んでいます'); return
    notify(f'段階11 対戦の学習（{name}）を開始（Colab）', f'学習 {hm(left * 60)}', ['rocket'])
    with Reporter(time.time() + left * 60):
        run('train_ppo.py', '--core', CORE, '--init', init, '--ckpt', d, '--decks', DECKS, '--my-decks', DECKS, '--deck-weighting', 'uniform',
            '--rule-frac', RULE_FRAC, '--rule-decks', DECKS, '--rule-workers', os.cpu_count(), '--envs', ENVS, '--lr', LR, '--warmup', 100,
            '--ent-start', 0.003, '--ent-end', 0.001, '--ent-anneal', 3000, '--log-every', 20, '--max-minutes', f'{left:.1f}', '--torch-threads', 2,
            *[y for k, v in PLUS.items() for y in ('--' + k.replace('_', '-'), v)])

CHOICE = f'{TOP_DIR}/choice.json'   # 予選の結果。Drive に置き、切れたあとはやり直さない
if not os.path.exists(CHOICE):
    for name in STARTS:
        train(name, QUALIFY_MINUTES)
    a, b = STARTS
    for name, f in ((a, 'imitated_first'), (b, 'direct')):
        shutil.copyfile(f'{STARTS[name][0]}/policy_latest.pt', f'{SRC}/{f}.pt')
    run('duel.py', '--core', CORE, '--decks', DECKS, '--kinds', 'new,variant', '--games', 8000, '--a', 'imitated_first.pt', '--b', 'direct.pt', '--out', f'{SRC}/qualify.json')
    q = json.load(open(f'{SRC}/qualify.json'))
    json.dump({'winner': a if q['win_rate'] >= 0.5 else b, 'win_rate_of_imitated_first': q['win_rate']}, open(CHOICE, 'w'), ensure_ascii=False)
C = json.load(open(CHOICE)); WINNER = C['winner']
notify('段階11 予選の結果（Colab）', f"「{WINNER}」を続けます（「手本を見てから」側の勝率 {C['win_rate_of_imitated_first']:.1%}）", ['mag'])
train(WINNER, QUALIFY_MINUTES + MAIN_MINUTES)
"""),
    md("## D. 確かめる（探索なし）"),
    code("""
write_status('評価中', '')
AFTER = f'{SRC}/after.pt'; shutil.copyfile(f'{RUN_DIR}/policy_latest.pt', AFTER)
run('export.py', AFTER, f'{SRC}/after.onnx')
run('measure.py', '--bundle', BUNDLE, '--old-decks', OLD, '--games', MEASURE_GAMES, '--out', f'{SRC}/measure.json',
    f'学習前={BASE_ONNX}', f'学習後={SRC}/after.onnx', 'rules')
for kinds, out in (('new,variant', 'duel_new'), ('old', 'duel_old')):
    run('duel.py', '--core', CORE, '--decks', DECKS, '--kinds', kinds, '--a', AFTER, '--b', BASE, '--out', f'{SRC}/{out}.json')
"""),
    code("""
# 結果をまとめて Drive に保存し、表示（この出力を貼って返してください）。そのあとランタイムを切る
try:
    M = json.load(open(f'{SRC}/measure.json'))
    lines = ['14デッキのルールBotへの勝率｜第11弾のデッキ｜いままでのデッキ']
    for k, r in M.items():
        lines.append(f"{'ルールBot自身' if k == 'rules' else k}｜{r['new']['win_rate']:.0%} ± {r['new']['stderr']:.0%}｜" + (f"{r['old']['win_rate']:.0%} ± {r['old']['stderr']:.0%}" if 'old' in r else '-'))
    D = {k: json.load(open(f'{SRC}/{k}.json')) for k in ('duel_new', 'duel_old')}
    lines.append(f"学習後 対 学習前（直接対決）｜第11弾 {D['duel_new']['win_rate']:.0%}｜いままで {D['duel_old']['win_rate']:.0%}")
    lines.append('第11弾のデッキごと（学習前 → 学習後）: ' + '、'.join(f"{k} {M['学習前']['new']['decks'][k]:.0%} → {v:.0%}" for k, v in M['学習後']['new']['decks'].items()))
    onnx = shutil.copyfile(f'{SRC}/after.onnx', f'{SWB}/results/stage11_{RUN_NAME}_{STAMP}.onnx')
    json.dump({'stamp': STAMP, 'choice': C, 'measure': M, 'duel': D, 'last': (read_jsonl(f'{RUN_DIR}/history.jsonl', last=1) or [None])[0]},
              open(f'{SWB}/results/stage11_{STAMP}.json', 'w'), indent=1, ensure_ascii=False)
    lines.append(f"選ばれた始め方: {WINNER}（予選で「手本を見てから」側の勝率 {C['win_rate_of_imitated_first']:.1%}）")
    text = '\\n'.join(lines); print(text); print(onnx)
    write_status('完了', text); notify('段階11 完了（Colab）', text, ['white_check_mark'])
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
out = HERE / "stage11_learn_set11_colab.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(out)
