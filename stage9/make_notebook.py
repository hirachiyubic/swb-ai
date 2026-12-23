"""stage9_partner_colab.ipynb を作る（練習相手を強くしてから、それを相手に BOT2 を鍛える。L4 で約 6 時間）。

    python -B stage9/make_notebook.py

スクリプト本体は埋め込むので、スクリプトを直したらこれを実行し直す。学習は stage3/train_ppo.py を 2 回使う。
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "stage3"))
from notebook_common import NOTIFY_CELL  # noqa: E402

NTFY_TOPIC = "swb-ppo-p2yfusaf62cz"  # 段階3〜8と同じ宛先


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


def embed(path: Path):
    return code(f"%%writefile /content/{path.name}\n" + path.read_text(encoding="utf-8"))


cells = [
    md("""
# 段階9：練習相手を実戦並みに強くしてから、BOT2 を後攻多めで鍛える（L4・約 6 時間）

**始める前に**：`bot2_m3_m2_ladderfix2.onnx`（いまの BOT2）と `ppo_fc_allclass_v1.onnx`（相手役の出発点。全クラスで打てるモデル）を、Drive の `swb/models/` に置いてください。

**L4 GPU ランタイム**を選び、「ランタイム → すべてのセルを実行」を押すだけです（A100 でも動きます）。

1. **相手役を鍛える（`PARTNER_MINUTES`）**：相手役が 7 クラスの上位デッキを持ち、いまの BOT2 に勝てるように学びます。ネメシスを多めにします。
   終わったら、いまの BOT2 の勝率が下がったかを測ります。下がっていなければ相手役は強くなっていないので、2 を飛ばして結果だけ出します。
2. **BOT2 を鍛える（`BOT2_MINUTES`）**：BOT2 が、対局の 6 割はその相手役と、残りは自分自身と打ちます。7 割は後攻です。
3. **確かめる（1 の後と合わせて約 50 分）**：探索つき（2/8）で、いまの BOT2 と新しい BOT2 を、いままでの相手役と新しい相手役の両方に当てます。

保存先は Drive `swb/ppo/partner_v1/` と `swb/ppo/bot2_partner_v1/` で、ほかの学習には触りません。切れても、もう一度「すべてのセルを実行」を押せば続きから進みます。

**注意**：Colab はタブを閉じたり PC がスリープしたりすると止まります。
"""),
    code("""
# 設定（必要なら変えてから「すべてのセルを実行」）
import time; T0 = time.time()
PARTNER_RUN, BOT2_RUN = 'partner_v1', 'bot2_partner_v1'   # Drive の ppo/ の下。同じ名前なら続きから
PARTNER_MINUTES, BOT2_MINUTES = 120, 180
ENVS = 8192               # 同時対戦数
MY_DECK = 'Nightmare-Champ'
TOP = 20                  # クラスごとに使う、レート上位のデッキ数
PARTNER_BOOST = '7:3'     # 相手役が持つクラスの倍率（ネメシス 3 倍。後攻で 9 勝 22 敗だったため）
OPP_BOOST = '7:2,5:1.5,1:1.5'  # BOT2 が当たるクラスの倍率（後攻で負け越しているクラス）
SECOND_FRAC = 0.7         # BOT2 が後攻になる割合
PARTNER_SHARE = 0.6       # BOT2 が相手役と打つ割合（残りは自分自身）
LR = 5e-5                 # 学習率。手元の小さな試しでは 1e-4 で相手役が弱くなり、3e-5 で保てた
EVAL_PAIRS, EVAL_MINUTES = 84, 12  # 最後の評価。組み合わせごとの対局数（先後入れ替えで 2 倍）と時間の上限
PLUS = dict(oracle_critic=1, value_distill=0.5, critic_warmup=30, threat_aux=0.1, upgo=0.5)  # 段階6の部品
REFRESH_DECKS = True      # 始めに SV AiRENA からデッキを取り直す
GATE = True               # 相手役が強くなっていなければ、BOT2 の学習を飛ばす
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
if subprocess.run(['nvidia-smi'], capture_output=True).returncode != 0:
    raise SystemExit('GPU がありません。「ランタイム → ランタイムのタイプを変更」で L4 か A100 を選んでください')
"""),
    code("""
# 2. Google Drive をつなぎ、始めるモデルを確かめる（足りなければここで止まります）
from google.colab import drive
drive.mount('/content/drive')
import glob, shutil
SWB = '/content/drive/MyDrive/swb'
PARTNER_DIR, BOT2_DIR, LOGS = f'{SWB}/ppo/{PARTNER_RUN}', f'{SWB}/ppo/{BOT2_RUN}', f'{SWB}/stage9/logs'
for d in (f'{SWB}/wheels', f'{SWB}/results', f'{SWB}/models', PARTNER_DIR, BOT2_DIR, LOGS):
    os.makedirs(d, exist_ok=True)
STAMP = time.strftime('%Y%m%d_%H%M')
RUN, RUN_DIR = PARTNER_RUN, PARTNER_DIR   # 通知のセルが使う
STATUS_FILE, SRC = f'{LOGS}/status.txt', '/content'
def find(name):   # swb/models/ か、MyDrive の直下
    for d in (f'{SWB}/models', '/content/drive/MyDrive', SWB):
        if os.path.exists(f'{d}/{name}'):
            return f'{d}/{name}'
    raise SystemExit(f'{name} が見つかりません。プロジェクトから落として、Drive の swb/models/ に置いてください')
BOT2_ONNX, PARTNER_ONNX = find('bot2_m3_m2_ladderfix2.onnx'), find('ppo_fc_allclass_v1.onnx')
print(BOT2_ONNX, PARTNER_ONNX, sep='\\n')
"""),
    code("# 2b. " + NOTIFY_CELL.strip("\n")),
    code("""
# 3. swb-core を固定コミットで取得（2.1.0-rc.3、段階0〜8と同じ）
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
# 5. ONNX から重みを戻す
import torch
def onnx_to_pt(src, dst):
    import onnx, onnx.numpy_helper as nh
    w = {i.name: torch.from_numpy(nh.to_array(i).copy()) for i in onnx.load(str(src)).graph.initializer}
    torch.save({'model': {k: w[k] for k in ('body.0.weight', 'body.0.bias', 'body.2.weight', 'body.2.bias', 'policy.weight', 'policy.bias', 'value.weight', 'value.bias')},
                'args': {'hidden': w['body.0.weight'].shape[0], 'hidden2': w['body.2.weight'].shape[0]}, 'update': 0, 'source': str(src)}, dst)
onnx_to_pt(BOT2_ONNX, '/content/bot2.pt'); onnx_to_pt(PARTNER_ONNX, '/content/partner_init.pt')
"""),
    md("## スクリプト（実行するとファイルに書き出されるだけです）"),
    code("%%writefile /content/opponent_decks.json\n" + (ROOT / "data" / "opponent_decks.json").read_text(encoding="utf-8")),
    code("%%writefile /content/train_decks.json\n" + (ROOT / "data" / "train_decks_all.json").read_text(encoding="utf-8")),
    code("%%writefile /content/cards.json\n" + (ROOT / "data" / "cards.json").read_text(encoding="utf-8")),
    embed(ROOT / "stage5" / "make_ranked_decks.py"),
    embed(ROOT / "stage6" / "make_allclass_decks.py"),
    embed(ROOT / "stage2" / "train_bc.py"),
    embed(ROOT / "stage6" / "plus.py"),
    embed(ROOT / "stage3" / "train_ppo.py"),
    embed(ROOT / "stage4" / "exit_common.py"),
    embed(ROOT / "stage4" / "eval_exit.py"),
    code("""
# 学習に使うデッキ。ランキングを取り直し（失敗したら埋め込みの一覧）、クラスごとに上位だけ残す
import json
if REFRESH_DECKS:
    rc = subprocess.run([sys.executable, '-B', 'make_ranked_decks.py', '--agents', 'swbai', '--base', 'opponent_decks.json',
                         '--cards', 'cards.json', '--leaderboard-top', '5000', '--out', 'train_decks_new.json'], cwd=SRC).returncode
    if rc == 0:
        os.replace('/content/train_decks_new.json', '/content/train_decks.json')
    else:
        print('取り直せなかったので、埋め込みの一覧を使います')
subprocess.run([sys.executable, '-B', 'make_allclass_decks.py', '--decks', 'train_decks.json', '--my-top', str(TOP), '--opp-top', str(TOP), '--boost', OPP_BOOST,
                '--out', 'all_decks.json', '--my-out', 'partner_decks.json', '--eval-me-out', 'unused.json'], cwd=SRC, check=True)
OPP_CLASS_BOOST = json.load(open('/content/all_decks.json'))['class_boost']
mine = [d for d in json.load(open('/content/opponent_decks.json'))['decks'] if d['agent'] == MY_DECK]
assert len(mine) == 1, MY_DECK
json.dump({'decks': mine}, open('/content/bot2_deck.json', 'w'), ensure_ascii=False)
"""),
    md("## A. 相手役を鍛え、続けて BOT2 を鍛える"),
    code("""
def spent(d):   # これまでに学習した分数（切れたあとの続きで、残りの時間だけ回すため）
    return sum(r['rollout_s'] + r['update_s'] for r in read_jsonl(f'{d}/history.jsonl')) / 60

def train(name, d, minutes, extra):
    global RUN, RUN_DIR
    RUN, RUN_DIR = name, d
    left = minutes - spent(d)
    if left < 1 and os.path.exists(f'{d}/policy_latest.pt'):
        print(f'{name} は学習済みです'); return
    cmd = [sys.executable, '-B', 'train_ppo.py', '--core', '/content/swb-core', '--ckpt', d, '--envs', str(ENVS), '--device', DEVICE,
           '--deck-weighting', 'uniform', '--log-every', '50', '--max-minutes', f'{left:.1f}', '--torch-threads', '2', '--opp-value', '1', '--ent-start', '0.0003', '--lr', str(LR)] + extra
    for k, v in PLUS.items():
        cmd += ['--' + k.replace('_', '-'), str(v)]
    print('$', ' '.join(cmd), flush=True)
    notify(f'{name} 開始（Colab）', f'学習 {hm(left * 60)}', ['rocket'])
    with Reporter(time.time() + left * 60), open(f'{LOGS}/{name}_{STAMP}.log', 'a') as lf, \\
            subprocess.Popen(cmd, cwd=SRC, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as p:
        for line in p.stdout:
            if 'Warning' in line or 'warn(' in line:
                continue
            print(line, end='', flush=True); lf.write(line); lf.flush()
    if p.returncode != 0:
        notify(f'{name} が止まりました（Colab）', f'終了コード {p.returncode}。ログ: stage9/logs/', ['warning'])
        raise SystemExit(f'{name} が終了コード {p.returncode} で止まりました')

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
# 相手役：自分の席 = 相手役（7 クラスの上位デッキ）、相手の席 = いまの BOT2。BOT2 が後攻になる局を多めにする
train(PARTNER_RUN, PARTNER_DIR, PARTNER_MINUTES,
      ['--init', '/content/partner_init.pt', '--decks', '/content/bot2_deck.json', '--my-decks', '/content/partner_decks.json', '--my-boost', PARTNER_BOOST,
       '--fixed-opp', '/content/bot2.pt', '--past-frac', '0.9', '--learn', 'mine', '--second-frac', str(round(1 - SECOND_FRAC, 3))])
shutil.copyfile(f'{PARTNER_DIR}/policy_latest.pt', '/content/partner.pt')

# 相手役の確認：いまの BOT2 が、新しい相手役に、いままでの相手役（自分自身）より勝てなくなったか。
# 勝率が下がっていなければ、BOT2 を 3 時間鍛えても無駄なので飛ばす
NETS = {'いまのBOT2': '/content/bot2.pt', '新しいBOT2': f'{BOT2_DIR}/policy_latest.pt', 'いままでの相手役': '/content/bot2.pt', '新しい相手役': '/content/partner.pt'}
res = {}
def match(a, b):
    k = f'{a} 対 {b}'
    ver = (f'_{BOT2_RUN}_{spent(BOT2_DIR):.0f}' if a == '新しいBOT2' else '') + (f'_{PARTNER_RUN}_{spent(PARTNER_DIR):.0f}' if b == '新しい相手役' else '')
    out = f'{LOGS}/eval_{list(NETS).index(a)}{list(NETS).index(b)}{ver}.json'   # Drive に置き、切れたあとは測り直さない（学習を足したら測り直す）
    if k not in res:
        if not os.path.exists(out):
            write_status('評価中', k)
            subprocess.run([sys.executable, '-B', 'eval_exit.py', '--core', '/content/swb-core', '--a', NETS[a], '--b', NETS[b], '--my-deck', MY_DECK, '--decks', '/content/opponent_decks.json',
                            '--alpha', '0.5', '--pairs', str(EVAL_PAIRS), '--max-minutes', str(EVAL_MINUTES), '--out', out], cwd=SRC, check=True)
        res[k] = json.load(open(out))
    return res[k]['win_rate']
DROP = match('いまのBOT2', 'いままでの相手役') - match('いまのBOT2', '新しい相手役')
BOT2_TRAINED = DROP > 0 or not GATE
print(f'相手役が替わって、いまの BOT2 の勝率は {DROP:+.0%} 下がりました')
notify('相手役の確認（Colab）', f'いまのBOT2の勝率が {DROP:.0%} 下がった。' + ('BOT2の学習に進みます' if BOT2_TRAINED else '相手役が強くなっていないので、BOT2の学習は飛ばします'), ['mag'])

# BOT2：相手の席 = 鍛えた相手役
if BOT2_TRAINED:
    train(BOT2_RUN, BOT2_DIR, BOT2_MINUTES,
          ['--init', '/content/bot2.pt', '--decks', '/content/all_decks.json', '--class-boost', OPP_CLASS_BOOST, '--my-deck', MY_DECK, '--my-deck-file', '/content/bot2_deck.json',
           '--fixed-opp', '/content/partner.pt', '--past-frac', str(PARTNER_SHARE), '--second-frac', str(SECOND_FRAC)])
"""),
    md("## B. 確かめる（探索 2/8・価値の重み 0.5。数字は BOT2 側の勝率）"),
    code("""
match('いまのBOT2', '新しい相手役')
match('いまのBOT2', 'いままでの相手役')
if BOT2_TRAINED:
    match('新しいBOT2', '新しい相手役')
    match('新しいBOT2', 'いままでの相手役')
"""),
    code("""
# 結果をまとめて Drive に保存し、表示（この出力を貼って返してください）。そのあとランタイムを切る
try:
    lines = ['組み合わせ｜勝率｜先攻｜後攻｜ネメシス相手']
    for k, r in res.items():
        lines.append(f"{k}｜{r['win_rate']:.0%} ± {r['stderr']:.0%}（{r['games']} 局）｜{r['first']:.0%}｜{r['second']:.0%}｜{r['by_class'].get('ネメシス', float('nan')):.0%}")
    saved = []
    for name, d in ((PARTNER_RUN, PARTNER_DIR), (BOT2_RUN, BOT2_DIR)):
        if os.path.exists(f'{d}/ppo_policy.onnx'):
            saved.append(shutil.copyfile(f'{d}/ppo_policy.onnx', f'{SWB}/results/stage9_{name}_{STAMP}.onnx'))
    hist = {n: (read_jsonl(f'{d}/history.jsonl', last=1) or [None])[0] for n, d in ((PARTNER_RUN, PARTNER_DIR), (BOT2_RUN, BOT2_DIR))}
    json.dump({'stamp': STAMP, 'eval': res, 'last': hist, 'onnx': saved}, open(f'{SWB}/results/stage9_{STAMP}.json', 'w'), indent=1, ensure_ascii=False)
    text = '\\n'.join(lines); print(text); print('\\n'.join(saved))
    write_status('完了', text); notify('段階9 完了（Colab）', text, ['white_check_mark'])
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
out = HERE / "stage9_partner_colab.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(out)
