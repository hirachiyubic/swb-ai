"""stage2_colab.ipynb を作る。スクリプト本体は gen_bc.py / train_bc.py / eval_bc.py から %%writefile で埋め込むので、
スクリプトを直したらこれを実行し直してノートブックも更新する。

    python -B stage2/make_notebook.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


def embed(name):
    return code(f"%%writefile /content/{name}\n" + (HERE / name).read_text(encoding="utf-8"))


cells = [
    md("""
# 段階2：BC（模倣学習）— 棋譜づくり → 学習 → 評価

swb-core 付属の探索 Bot（Teacher）同士のネメシスミラーで棋譜を作り、小さな方策ネットに真似させます。
結果はすべて Google Drive の `MyDrive/swb/bc/` に保存され、途中で切れても**同じセルを実行し直せば続きから**再開します。

**使い方**
1. **棋譜づくり（GPU 不要）**：「ランタイムのタイプを変更」で **CPU**（ハイメモリがあればそれ）を選び、セル 1〜4 と「A. 棋譜づくり」を実行。
   1 回の実行は `MAX_MINUTES` 分で区切ります。目標の `SHARDS` に届くまで、何度でも実行し直してください。
2. **学習（L4）**：ランタイムを **L4 GPU** に変え、セル 1〜4 と「B. 学習」「C. 評価」を実行。
3. 最後のセルの出力（JSON）を貼って返してください。
"""),
    code("""
# 1. マシンの確認
!nproc; free -g | head -2
!nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo "GPU なし（CPU ランタイム）"
"""),
    code("""
# 2. Google Drive をつなぐ
from google.colab import drive
drive.mount('/content/drive')
import os
SWB = '/content/drive/MyDrive/swb'
DATA, CKPT = f'{SWB}/bc/data', f'{SWB}/bc/ckpt'
for d in (f'{SWB}/wheels', f'{SWB}/results', DATA, CKPT):
    os.makedirs(d, exist_ok=True)
"""),
    code("""
# 3. swb-core を固定コミットで取得（2.1.0-rc.3、段階0と同じ）
COMMIT = 'f6b67e82b28889f0355bb3f59b647ba340b7bbc5'
!rm -rf /content/swb-core && git clone -q https://github.com/SZBAI/swb-core /content/swb-core
!cd /content/swb-core && git checkout -q {COMMIT} && git log -1 --format='%H %ad'
"""),
    code("""
# 4. 段階0で Drive に保存した wheel を入れる（無ければビルドして保存、数分）
import glob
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
    md("## スクリプト（実行するとファイルに書き出されるだけです）"),
    embed("gen_bc.py"),
    embed("train_bc.py"),
    embed("eval_bc.py"),
    md("""
## A. 棋譜づくり（CPU ランタイム）
1 シャード = 100 局（約 1 万局面）。開発用の 4 コアでは 1 時間に約 5 万局面でした。コア数に比例して速くなります。
まずは `SHARDS = 20`（約 20 万局面）で最後の評価まで通し、良さそうなら数字を増やして同じセルを実行し直します（続きから作ります）。
ランタイムの CPU コア数は最初のセルの `nproc` で分かります。
"""),
    code("""
SHARDS = 20         # 目標のシャード数（既にある分は飛ばす）。増やして実行し直せば続きから
MAX_MINUTES = 170   # 1 回の実行で新しいシャードを始める締め切り（Colab の切断前に止める）
!cd /content && python -B gen_bc.py --core /content/swb-core --out {DATA} --shards {SHARDS} --max-minutes {MAX_MINUTES}
!ls {DATA} | grep -c '^shard_' ; du -sh {DATA}
"""),
    md("""
## B. 学習（L4 GPU ランタイム）
`last.pt` があれば続きから再開します。300 シャード（約 300 万局面、約 6 GB）でも L4 の GPU メモリ（24 GB）に載ります。
"""),
    code("""
# 20 シャード（約 20 万局面）なら EPOCHS=10・1024/512 で十分。100〜300 シャードでは下の大きめの設定にする。
# 設定を変えると last.pt からは再開せず最初から学習する（best.pt は上書きされる）。
EPOCHS = 30
HIDDEN, HIDDEN2 = 2048, 1024   # 約 580 万パラメータ。1 手の推論は CPU でも 1 ミリ秒未満の見込み
CKPT_RUN = f'{CKPT}/h{HIDDEN}_e{EPOCHS}'   # 設定ごとに別フォルダに保存（前の結果を消さない）
!cd /content && python -B train_bc.py --data {DATA} --ckpt {CKPT_RUN} --epochs {EPOCHS} --hidden {HIDDEN} --hidden2 {HIDDEN2}
"""),
    md("## C. 評価（ランダムと Teacher に、先後入れ替えで各 200 局）"),
    code("""
!cd /content && python -B eval_bc.py --core /content/swb-core --model {CKPT_RUN}/best.pt --games 100 --opponents random,teacher:2:8 | tee /content/eval.json
"""),
    code("""
# 結果をまとめて Drive に保存し、表示（この出力を貼って返してください）
import json, time, glob
hist = [json.loads(l) for l in open(f'{CKPT_RUN}/history.jsonl')]
t = open('/content/eval.json').read(); ev = json.loads(t[t.rindex('\\n{\\n') + 1:] if '\\n{\\n' in t else t[t.index('{'):])
summary = {'run': CKPT_RUN, 'shards': len(glob.glob(f'{DATA}/shard_*.npz')), 'last_epoch': hist[-1], 'best_val_acc': max(h['val_acc'] for h in hist), 'eval': ev}
path = f"{SWB}/results/stage2_{time.strftime('%Y%m%d_%H%M')}.json"
json.dump(summary, open(path, 'w'), indent=2)
print(path); print(json.dumps(summary, indent=1, ensure_ascii=False))
"""),
]

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
out = HERE / "stage2_colab.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(out)
