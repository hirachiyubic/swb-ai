"""続きの学習用の stage16_token_v3_colab.ipynb と、Drive に置く token16_v3.zip を作る。python -B stage16/make_notebook.py --assets DIR --out DIR

DIR（--assets）は段階15 の code フォルダ＋teacher.bin（写す元）＋fc50M.bin（5,000 万局版の全結合）＋start.pt（前回の policy.pt。Drive に前回の保存が見つからないときに使う）。
"""
import argparse
import ast
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ["bundle.json", "decks15.json", "space.pt", "order2.npz", "feats.py", "fastnet.py", "amxnet.py", "card_net.py", "plus.py", "share.py", "train_bc.py", "train_ppo.py"]
MINE = ["tokennet.py", "train_token.py", "export_token.py"]


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}


def code(t):
    t = t.strip("\n")
    ast.parse("\n".join(l for l in t.splitlines() if not l.lstrip().startswith(("!", "%"))))
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.splitlines(keepends=True)}


CELLS = [
    md("""
# 段階16：Transformer（3 層）の自己対戦を続きから回す

**始める前に 1 回だけ**：`token16_v3.zip` を Google Drive の **`swb/`** フォルダに置いてください（解凍しなくて大丈夫です）。前回の `swb/token16/token_v2/` は、そのまま残しておいてください。

**L4 GPU ランタイム**を選び、「ランタイム → すべてのセルを実行」を押します（A100 でも動きます）。

- 前回の `token_v2` の続きから始めます。`token_v2` は読むだけで、書き換えません。新しい保存先は `swb/token16/token_v3/` です。
- はじめの数分で、その GPU で一番速い計算の分け方を自動で測って決めます（「速さを測って決めました」の行）。
- 合計 `MINUTES` 分で終わります（途中の測定も含みます）。切れても、もう一度「すべてのセルを実行」を押せば、残りの時間だけ続きます。
- 使うモデルは `policy.pt` です。

**見どころ**：30 分ごとに出る「強さ」の行です。「始めたときの自分に ○%」が 50% をはっきり超えていれば、前回より強くなっています。
"""),
    code("""
# 設定
RUN_NAME = 'token_v3'       # 新しい保存先の名前。同じ名前なら続きから
FROM_RUN = 'token_v2'       # 続きの元にする前回の学習（書き換えない）
MINUTES = 240               # この学習の合計時間（分）。学習率は、この終わりに向けて下がる
AUTO_DISCONNECT = True      # 終わったらランタイムを切る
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
hit = [p for p in (f'{SWB}/token16_v3.zip', '/content/drive/MyDrive/token16_v3.zip', '/content/token16_v3.zip') if os.path.exists(p)]
if not hit:
    raise SystemExit('token16_v3.zip が見つかりません。Google Drive の swb フォルダに置いてから、もう一度実行してください')
if RUN_NAME == FROM_RUN:
    raise SystemExit('RUN_NAME は FROM_RUN と違う名前にしてください（前回の学習を上書きしないため）')
SRC, OUT, OLD = '/content/token16', f'{SWB}/token16/{RUN_NAME}', f'{SWB}/token16/{FROM_RUN}'
shutil.rmtree(SRC, ignore_errors=True); os.makedirs(f'{OUT}/pool', exist_ok=True)
zipfile.ZipFile(hit[0]).extractall(SRC)
START = next((p for p in (f'{OLD}/last.pt', f'{OLD}/policy.pt') if os.path.exists(p)), f'{SRC}/start.pt')
if os.path.exists(f'{OUT}/last.pt'):
    print(f'{RUN_NAME} の続きから始めます')
else:
    for f in sorted(glob.glob(f'{OLD}/pool/*.pt'))[-12:]:  # 前回の過去の自分のうち新しい 12 個を、対戦相手に使う
        shutil.copy(f, f'{OUT}/pool/')
    print('始める元:', START if START.startswith(OLD) else f'zip に入れた {FROM_RUN} の重み（Drive に {FROM_RUN} の保存が見つからないため）')
!pip -q install --no-deps {glob.glob(SRC + '/swb_core-*.whl')[0]}
!pip -q install onnx onnxruntime
subprocess.run([sys.executable, '-c', 'import swb_core, torch; print("準備ができました。PyTorch", torch.__version__)'], check=True)
"""),
    code("""
# 2. 学習（保存は 5 分ごと。切れたら、すべてのセルをもう一度実行）
cmd = [sys.executable, '-u', '-B', 'train_token.py', '--out', OUT, '--minutes', str(MINUTES), '--start', START, '--foes', f'{SRC}/fc50M.bin']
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
ZIP, NB = "token16_v3.zip", "stage16_token_v3_colab.ipynb"
nb = {"cells": CELLS, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "L4"}, "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
(HERE / NB).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
(x.out / NB).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
with zipfile.ZipFile(x.out / ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for f in [*(x.assets / n for n in FILES), *(HERE / n for n in MINE), x.assets / "teacher.bin", x.assets / "fc50M.bin", x.assets / "start.pt", *x.assets.glob("swb_core-*.whl")]:
        z.write(f, f.name)
print("作りました:", x.out, round((x.out / ZIP).stat().st_size / 1e6), "MB")
