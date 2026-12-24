"""stage13_ranked_decks_colab.ipynb を作る（段階12 の続き。L4 で約 3 時間）。

    python -B stage13/make_notebook.py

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
           "stage12/card_net.py", "stage3/train_ppo.py", "stage11/make_decks.py", "stage11/rule_arena.py", "stage11/export.py",
           "stage11/measure.py", "stage11/duel.py"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


def embed(name):
    return code(f"%%writefile /content/s13/{Path(name).name}\n" + (ROOT / name).read_text(encoding="utf-8"))


cells = [
    md("""
# 段階13：上位が実際に使っている第11弾のデッキで鍛える（L4・約 3 時間）

**段階12 の Colab が最後まで終わってから**始めてください。段階12 のモデルを Drive から自動で見つけて、その続きから鍛えます。新しく置くファイルはありません。

**L4 GPU ランタイム**を選び、「ランタイム → すべてのセルを実行」を押すだけです（A100 でも動きます）。

段階12 までの第11弾のデッキは、自作の 14 個とその入れ替えだけでした。ここでは、12月24日のランキングでレート1500以上のエージェントが使っていた 46 種類を加え、デッキの半分をこれにします。

1. **対戦して学ぶ（`MAIN_MINUTES`）**：自分自身とルールBotを相手に鍛えます。どちらの席も、ランキングのデッキ・自作のデッキ・いままでのデッキを持ちます。
2. **確かめる（約 15 分）**：学習の前と後のモデルを、ランキングのデッキどうしで直接戦わせます。ルールBotへの勝率と、いままでのデッキの強さも測ります。

保存先は Drive の `swb/ppo/set11_v3/` です。段階12 までのファイルは変えません。切れても、もう一度「すべてのセルを実行」を押せば続きから進みます。

**見どころ**：最後の表の「段階13 対 段階12｜ランキングのデッキ」が 50% を超えていれば、強くなっています。

**注意**：Colab はタブを閉じたり PC がスリープしたりすると止まります。
"""),
    code("""
# 設定（必要なら変えてから「すべてのセルを実行」）
import time; T0 = time.time()
RUN_NAME = 'set11_v3'     # Drive の ppo/ の下。同じ名前なら続きから
FROM_RUN = 'set11_v2'     # 始めるモデル（段階12 の保存先）
MAIN_MINUTES = 150        # 対戦して学ぶ時間
OLD_KEEP = 0.2            # いままでのデッキで、前のモデルの打ち方から離れすぎないようにする強さ（0 で使わない）
ENVS = 8192               # 同時対戦数
RULE_FRAC = __RULE__          # そのうち、ルールBot が相手の割合
LR = 1e-4
RANKED_SHARE = 0.5        # ランキングのデッキの割合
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
RUN, RUN_DIR, LOGS, SRC = RUN_NAME, f'{SWB}/ppo/{RUN_NAME}', f'{SWB}/stage13/logs', '/content/s13'
for d in (RUN_DIR, LOGS, SRC, f'{SWB}/results', f'{SWB}/models'):
    os.makedirs(d, exist_ok=True)
STAMP = time.strftime('%Y%m%d_%H%M')
STATUS_FILE = f'{LOGS}/status.txt'
def find(name):   # swb/models/ か、MyDrive の直下
    for d in (f'{SWB}/models', '/content/drive/MyDrive', SWB):
        if os.path.exists(f'{d}/{name}'):
            return f'{d}/{name}'
    raise SystemExit(f'{name} が見つかりません。プロジェクトから落として、Drive の swb/models/ に置いてください')
BASE_ONNX = find('ppo_fc_allclass_v1.onnx')
DONE = sorted(glob.glob(f'{SWB}/results/stage12_{FROM_RUN}_*.onnx'))   # 段階12 が最後まで終わると、できるファイル
INIT = f'{RUN_DIR}/init.pt'
if not os.path.exists(INIT):
    src = f'{SWB}/ppo/{FROM_RUN}/policy_latest.pt'
    if not DONE or not os.path.exists(src):
        raise SystemExit('段階12 の結果が見つかりません。段階12 の Colab を最後まで回してから、もう一度実行してください')
    shutil.copyfile(src, INIT + '.tmp'); os.replace(INIT + '.tmp', INIT)   # 段階12 をあとで続けても、始点が変わらないように写しておく
print(BASE_ONNX); print(INIT)
"""),
    code("# 2b. " + NOTIFY_CELL.strip("\n")),
    md("## スクリプト（実行するとファイルに書き出されるだけです）"),
    code("%%writefile /content/s13/train_decks_all.json\n" + (ROOT / "data" / "train_decks_all.json").read_text(encoding="utf-8")),
    code("%%writefile /content/s13/ranked_decks_s11.json\n" + (ROOT / "data" / "ranked_decks_s11.json").read_text(encoding="utf-8")),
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
        notify('段階13 が止まりました（Colab）', f'{script} が終了コード {p.returncode}。ログ: stage13/logs/', ['warning'])
        raise SystemExit(f'{script} が終了コード {p.returncode} で止まりました')

DECKS, OLD, BASE = f'{SRC}/set11_decks.json', f'{SRC}/old_decks.json', f'{SRC}/before.pt'
run('make_decks.py', '--bundle', BUNDLE, '--old', 'train_decks_all.json', '--ranked', 'ranked_decks_s11.json', '--ranked-share', RANKED_SHARE,
    '--repeat', 3, '--old-top', 8, '--out', DECKS, '--old-out', OLD)
run('export.py', BASE_ONNX, BASE)
"""),
    md("## B. 対戦して学ぶ"),
    code("""
def spent(d):   # これまでに学習した分数（切れたあとの続きで、残りの時間だけ回すため）
    return sum(r['rollout_s'] + r['update_s'] for r in read_jsonl(f'{d}/history.jsonl')) / 60

left = MAIN_MINUTES - spent(RUN_DIR)
if left < 1 and os.path.exists(f'{RUN_DIR}/policy_latest.pt'):
    print(f'{MAIN_MINUTES} 分までの学習は済んでいます')
else:
    notify('段階13 対戦の学習を開始（Colab）', f'学習 {hm(left * 60)}', ['rocket'])
    with Reporter(time.time() + left * 60):
        run('train_ppo.py', '--core', CORE, '--init', INIT, '--ckpt', RUN_DIR, '--decks', DECKS, '--my-decks', DECKS, '--deck-weighting', 'uniform',
            '--rule-frac', RULE_FRAC, '--rule-decks', DECKS, '--rule-workers', os.cpu_count(), '--envs', ENVS, '--lr', LR, '--warmup', 100,
            '--ref-old', BASE, '--ref-old-coef', OLD_KEEP,
            '--ent-start', 0.005, '--ent-end', 0.001, '--ent-anneal', 3000, '--log-every', 20, '--max-minutes', f'{left:.1f}', '--torch-threads', 2,
            *[y for k, v in PLUS.items() for y in ('--' + k.replace('_', '-'), v)])
"""),
    md("## C. 確かめる（探索なし）"),
    code("""
write_status('評価中', '')
AFTER = f'{SRC}/after.pt'; shutil.copyfile(f'{RUN_DIR}/policy_latest.pt', AFTER)
run('export.py', AFTER, f'{SRC}/after.onnx')
run('export.py', INIT, f'{SRC}/init.onnx')
run('measure.py', '--bundle', BUNDLE, '--old-decks', OLD, '--games', MEASURE_GAMES, '--out', f'{SRC}/measure.json', f'段階12={SRC}/init.onnx', f'段階13={SRC}/after.onnx')
DUELS = {'duel_ranked': ('段階13 対 段階12｜ランキングのデッキ', 'ranked', INIT), 'duel_new': ('段階13 対 段階12｜自作の第11弾のデッキ', 'new,variant', INIT),
         'duel_old': ('段階13 対 段階12｜いままでのデッキ', 'old', INIT)}
for out, (_, kinds, foe) in DUELS.items():
    run('duel.py', '--core', CORE, '--decks', DECKS, '--kinds', kinds, '--a', AFTER, '--b', foe, '--out', f'{SRC}/{out}.json')
"""),
    code("""
# 結果をまとめて Drive に保存し、表示（この出力を貼って返してください）。そのあとランタイムを切る
try:
    M = json.load(open(f'{SRC}/measure.json'))
    lines = ['14デッキのルールBotへの勝率｜第11弾のデッキ｜いままでのデッキ']
    for k, r in M.items():
        lines.append(f"{k}｜{r['new']['win_rate']:.0%} ± {r['new']['stderr']:.0%}｜{r['old']['win_rate']:.0%} ± {r['old']['stderr']:.0%}")
    D = {k: json.load(open(f'{SRC}/{k}.json')) for k in DUELS}
    for k, (label, _, _) in DUELS.items():
        lines.append(f"{label}｜{D[k]['win_rate']:.0%} ± {D[k]['stderr']:.0%}")
    lines.append('第11弾のデッキごと（段階12 → 段階13）: ' + '、'.join(f"{k} {M['段階12']['new']['decks'][k]:.0%} → {v:.0%}" for k, v in M['段階13']['new']['decks'].items()))
    onnx = shutil.copyfile(f'{SRC}/after.onnx', f'{SWB}/results/stage13_{RUN_NAME}_{STAMP}.onnx')
    json.dump({'stamp': STAMP, 'measure': M, 'duel': D, 'last': (read_jsonl(f'{RUN_DIR}/history.jsonl', last=1) or [None])[0]},
              open(f'{SWB}/results/stage13_{STAMP}.json', 'w'), indent=1, ensure_ascii=False)
    text = '\\n'.join(lines); print(text); print(onnx)
    write_status('完了', text); notify('段階13 完了（Colab）', text, ['white_check_mark'])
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
out = HERE / "stage13_ranked_decks_colab.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(out)
