"""キマイラウィッチの 40 枚に絞る学習用の stage17_chimera_colab.ipynb と、Drive に置く token17_chimera.zip を作る。python -B stage17/make_notebook.py --assets DIR --out DIR

DIR（--assets）は段階15 の code フォルダ＋teacher.bin（写す元）＋fc50M.bin（5,000 万局版の全結合）＋start.pt（token_v3 の policy.pt。強さの測定で相手を打たせる。Drive に token_v3 がなければ、始める元にもなる）。
"""
import argparse
import ast
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ["bundle.json", "decks15.json", "space.pt", "order2.npz", "feats.py", "fastnet.py", "amxnet.py", "card_net.py", "plus.py", "share.py", "train_bc.py", "train_ppo.py"]
S16 = HERE.parent / "stage16"
MINE = [S16 / "tokennet.py", S16 / "train_token.py", S16 / "export_token.py", *(HERE / f"focus_{d}.json" for d in ("chimera", "nightmare6", "dragon"))]


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}


def code(t):
    t = t.strip("\n")
    ast.parse("\n".join(l for l in t.splitlines() if not l.lstrip().startswith(("!", "%"))))
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.splitlines(keepends=True)}


CELLS = [
    md("""
# 段階17：ネメシスに強いキマイラウィッチに絞って、Transformer を鍛える

**始める前に 1 回だけ**：`token17_chimera.zip` を Google Drive の **`swb/`** フォルダに置いてください（解凍しなくて大丈夫です）。`swb/token16/token_v3/` は、そのまま残しておいてください（なくても、zip の v3 から始められます）。

**A100 か L4 の GPU ランタイム**を選び、「ランタイム → すべてのセルを実行」を押します。

- 自分の席はいつも `DECK` の 40 枚です。相手の席は、半分が最近のランクマで使われたデッキ（そのうち半分が流行の人形ネメシス）、半分が 7 クラス均等の一覧です。
- 強さは、相手を v3 が打つ対戦で 30 分ごとに測ります。v3 は読むだけで、書き換えません。
- 合計 `MINUTES` 分で終わります（途中の測定も含みます）。切れても、もう一度「すべてのセルを実行」を押せば、残りの時間だけ続きます。

**見どころ**：30 分ごとの「強さ」の行と、その下の「相手別」の**ネメシス**です。今の v3 はこのデッキをまだ使いこなせないので、低い勝率から始まります。**1 時間で +10 ポイントに届かなければ**、止めてログを貼ってください。
"""),
    code("""
# 設定
DECK = 'chimera'                      # chimera（キマイラウィッチ）・nightmare6（別型のナイトメア）・dragon（フェイスドラゴン）
RUN_NAME = f'token_v5_{DECK}'         # 新しい保存先の名前。同じ名前なら続きから
FROM_RUNS = ['token_v3']              # 始める元（書き換えない）
MINUTES = 240                         # この学習の合計時間（分）。学習率は、この終わりに向けて下がる
AUTO_DISCONNECT = True                # 終わったらランタイムを切る
"""),
    code("""
# 1. マシンと Drive の確認
import glob, os, shutil, subprocess, sys, zipfile
if subprocess.run(['nvidia-smi'], capture_output=True).returncode:
    raise SystemExit('GPU がありません。「ランタイム → ランタイムのタイプを変更」で L4 か A100 を選んでください')
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout, 'CPU', os.cpu_count(), 'コア')
from google.colab import drive
drive.mount('/content/drive')
SWB = '/content/drive/MyDrive/swb'
hit = [p for p in (f'{SWB}/token17_chimera.zip', '/content/drive/MyDrive/token17_chimera.zip', '/content/token17_chimera.zip') if os.path.exists(p)]
if not hit:
    raise SystemExit('token17_chimera.zip が見つかりません。Google Drive の swb フォルダに置いてから、もう一度実行してください')
if RUN_NAME in FROM_RUNS:
    raise SystemExit('RUN_NAME は FROM_RUNS と違う名前にしてください（前回の学習を上書きしないため）')
SRC, OUT = '/content/token17', f'{SWB}/token16/{RUN_NAME}'
shutil.rmtree(SRC, ignore_errors=True); os.makedirs(f'{OUT}/pool', exist_ok=True)
zipfile.ZipFile(hit[0]).extractall(SRC)
START = []
for r in FROM_RUNS:
    p = next((p for p in (f'{SWB}/token16/{r}/last.pt', f'{SWB}/token16/{r}/policy.pt') if os.path.exists(p)), None)
    print(f'{r}:', p or 'Drive に見つかりません')
    START += [p] if p else []
if os.path.exists(f'{OUT}/last.pt'):
    print(f'{RUN_NAME} の続きから始めます')
else:
    START = START or [f'{SRC}/start.pt']  # zip に入れた token_v3 の重み
    for r in FROM_RUNS:  # 前回までの過去の自分のうち新しいものを、対戦相手に使う
        for f in sorted(glob.glob(f'{SWB}/token16/{r}/pool/*.pt'))[-8:]:
            shutil.copy(f, f'{OUT}/pool/')
!pip -q install --no-deps {glob.glob(SRC + '/swb_core-*.whl')[0]}
!pip -q install onnx onnxruntime
subprocess.run([sys.executable, '-c', 'import swb_core, torch; print("準備ができました。PyTorch", torch.__version__)'], check=True)
"""),
    code("""
# 2. 学習（保存は 5 分ごと。切れたら、すべてのセルをもう一度実行）
cmd = [sys.executable, '-u', '-B', 'train_token.py', '--out', OUT, '--minutes', str(MINUTES), '--foes', f'{SRC}/fc50M.bin',
       '--focus', f'{SRC}/focus_{DECK}.json', '--rival', f'{SRC}/start.pt', '--lr', '1e-4', '--lr-end', '5e-6', '--ent', '2e-3', '--ent-end', '3e-4', '--start', *START]
with open(f'{OUT}/train.log', 'a') as lf, subprocess.Popen(cmd, cwd=SRC, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as p:
    for line in p.stdout:
        if 'Warning' in line or 'warn(' in line or 'init.' in line:
            continue
        print(line, end='', flush=True); lf.write(line); lf.flush()
if p.returncode:
    raise SystemExit(f'学習が止まりました（終了コード {p.returncode}）。上の出力を貼って教えてください')
"""),
    code("""
# 3. Bot で使う形に書き出して、終わる
subprocess.run([sys.executable, '-B', 'export_token.py', f'{OUT}/policy.pt', f'{OUT}/onnx'], cwd=SRC, check=True)
print(open(f'{OUT}/eval.jsonl').read())
print('できたモデル:', f'{OUT}/policy.pt')
if AUTO_DISCONNECT:
    from google.colab import runtime
    drive.flush_and_unmount(); runtime.unassign()
"""),
]

ap = argparse.ArgumentParser()
ap.add_argument("--assets", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
x = ap.parse_args()
x.out.mkdir(parents=True, exist_ok=True)
ZIP, NB = "token17_chimera.zip", "stage17_chimera_colab.ipynb"
nb = {"cells": CELLS, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "L4"}, "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
(HERE / NB).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
(x.out / NB).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
with zipfile.ZipFile(x.out / ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for f in [*(x.assets / n for n in FILES), *MINE, x.assets / "teacher.bin", x.assets / "fc50M.bin", x.assets / "start.pt", *x.assets.glob("swb_core-*.whl")]:
        z.write(f, f.name)
print("作りました:", x.out, round((x.out / ZIP).stat().st_size / 1e6), "MB")
