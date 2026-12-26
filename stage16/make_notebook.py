"""stage16_token_colab.ipynb と、Drive に置く token16.zip を作る。python -B stage16/make_notebook.py --assets DIR --out DIR

DIR（--assets）は段階15 の code フォルダ＋teacher.bin（写す元）＋init.pt（あれば、写しの途中の Transformer）。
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
# 段階16：ポケカ 1 位と同じ作りの Transformer（3 層）を学習する

**始める前に 1 回だけ**：`token16.zip` を Google Drive の **`swb/`** フォルダに置いてください（解凍しなくて大丈夫です）。

**A100 GPU ランタイム**を選び、「ランタイム → すべてのセルを実行」を押します（L4 でも動きますが、数倍遅くなる見込みです）。

1. **写し**：いまの全結合モデルの打ち方を写します。
2. **自己対戦（PPO）**：全 7 クラスのデッキで自分自身と戦って強くなります。30 分ごとに、全結合モデルとの勝率を測ります。

保存先は Drive の `swb/token16/<RUN_NAME>/` です。切れても、もう一度「すべてのセルを実行」を押せば続きから進みます。

**見どころ**：「強さ：写す元の全結合に ○%」が 50% を超えたら、いまの全結合モデルより強くなっています。
"""),
    code("""
# 設定
RUN_NAME = 'token_v1'       # 同じ名前なら続きから
MINUTES = 240               # 学習する時間（分）
DISTILL_SAMPLES = 60e6      # 写しに使う局面の数
AUTO_DISCONNECT = True      # 終わったらランタイムを切る
"""),
    code("""
# 1. マシンと Drive の確認
import glob, os, shutil, subprocess, sys, time, zipfile
if subprocess.run(['nvidia-smi'], capture_output=True).returncode:
    raise SystemExit('GPU がありません。「ランタイム → ランタイムのタイプを変更」で A100 か L4 を選んでください')
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout, 'CPU', os.cpu_count(), 'コア')
from google.colab import drive
drive.mount('/content/drive')
SWB = '/content/drive/MyDrive/swb'
hit = [p for p in (f'{SWB}/token16.zip', '/content/drive/MyDrive/token16.zip', '/content/token16.zip') if os.path.exists(p)]
if not hit:
    raise SystemExit('token16.zip が見つかりません。Google Drive の swb フォルダに置いてから、もう一度実行してください')
SRC, OUT = '/content/token16', f'{SWB}/token16/{RUN_NAME}'
shutil.rmtree(SRC, ignore_errors=True); os.makedirs(OUT, exist_ok=True)
zipfile.ZipFile(hit[0]).extractall(SRC)
!pip -q install --no-deps {glob.glob(SRC + '/swb_core-*.whl')[0]}
!pip -q install onnx onnxruntime
subprocess.run([sys.executable, '-c', 'import swb_core, torch; print("準備ができました。PyTorch", torch.__version__)'], check=True)
"""),
    code("""
# 2. 学習（保存は 5 分ごと。切れたら、すべてのセルをもう一度実行）
cmd = [sys.executable, '-u', '-B', 'train_token.py', '--out', OUT, '--minutes', str(MINUTES), '--distill-samples', str(DISTILL_SAMPLES)]
if os.path.exists(f'{SRC}/init.pt'):
    cmd += ['--init', f'{SRC}/init.pt']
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
print('できたモデル:', OUT)
if AUTO_DISCONNECT:
    from google.colab import runtime
    drive.flush_and_unmount(); runtime.unassign()
"""),
]

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="", help="別の重みで作るときの名前。zip・ノートブック・保存先の名前が変わり、元のものと混ざらない")
ap.add_argument("--assets", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
x = ap.parse_args()
x.out.mkdir(parents=True, exist_ok=True)
ZIP, NB = f"token16{x.tag}.zip", f"stage16_token{x.tag}_colab.ipynb"
for c in CELLS:
    c["source"] = [l.replace("token16.zip", ZIP).replace("token_v1", f"token{x.tag}_v1") for l in c["source"]]
nb = {"cells": CELLS, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "A100"}, "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
(HERE / NB).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
(x.out / NB).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
with zipfile.ZipFile(x.out / ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for f in [*(x.assets / n for n in FILES), *(HERE / n for n in MINE), x.assets / "teacher.bin", *x.assets.glob("init.pt"), *x.assets.glob("swb_core-*.whl")]:
        z.write(f, f.name)
print("作りました:", x.out, round((x.out / ZIP).stat().st_size / 1e6), "MB")
