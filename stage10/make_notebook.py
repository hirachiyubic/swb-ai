"""stage10_set11_colab.ipynb を作る（第11弾の14デッキをルールBotで対戦させる。GPU 不要）。

    python -B stage10/make_notebook.py

スクリプト本体は埋め込むので、スクリプトを直したらこれを実行し直す。
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text, hidden=False):
    meta = {"cellView": "form"} if hidden else {}
    return {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


def embed(name):
    return code(f"%%writefile /content/set11/{name}\n" + (HERE / name).read_text(encoding="utf-8"))


cells = [
    md("""
# 第11弾：7クラス×2の14デッキを、ルールBotで対戦させる

「ランタイム → すべてのセルを実行」を押すだけです。**GPU は要りません**（CPU のランタイムで動きます）。

1. 対戦エンジン swb-core（第10弾まで対応）に、第11弾の78枚を足してビルドします。初回だけ数分かかり、2回目からは Drive に保存したものを使います。
2. 14デッキを総当たりで戦わせ、勝率と相性の表を出します。
3. 好きな2デッキの1試合を、日本語の実況で読めます。
4. 14デッキの動かし方とカードの一覧を表示します。

勝率は「このルールBot同士で戦った結果」です。人や強いAIが使ったときの強さとは違います。
"""),
    code("""
# 設定
GAMES = 20                    # 1組あたりの試合数（先攻と後攻を半分ずつ）。20 で合計 1,820 試合
DECK_A, DECK_B = 'royal_snow', 'dragon_ramp'   # 実況で見る2デッキ
SEED = 1                      # 変えると別の試合になる
USE_DRIVE = True              # ビルドしたエンジンと結果を Drive の swb/set11/ に保存する
"""),
    code("""
import glob, hashlib, os, shutil, sys
SAVE = '/content/set11_save'
if USE_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    SAVE = '/content/drive/MyDrive/swb/set11'
os.makedirs(SAVE, exist_ok=True); os.makedirs('/content/set11', exist_ok=True)
"""),
    md("## スクリプト（実行するとファイルに書き出されるだけです）"),
    *[embed(n) for n in ("set11_engine.patch", "set11_cards.py", "rulebot.py", "plans.py", "round_robin.py", "card_names.json", "howto.py", "watch.py")],
    md("## エンジンを用意する"),
    code("""
# swb-core を固定コミットで取得し、第11弾の部品とカードを足す
COMMIT = 'f6b67e82b28889f0355bb3f59b647ba340b7bbc5'
!rm -rf /content/swb-core && git clone -q https://github.com/SZBAI/swb-core /content/swb-core
!cd /content/swb-core && git checkout -q {COMMIT} && git apply /content/set11/set11_engine.patch && git status --short | wc -l
BUNDLE = '/content/set11/bundle11.json'
!python /content/set11/set11_cards.py /content/swb-core/data/bundle.json {BUNDLE}
assert os.path.exists(BUNDLE), 'カードのデータを作れませんでした。上のエラーを見てください'
"""),
    code("""
# ビルド（Drive に同じ版があれば、それを使う）。ふつうの swb-core の wheel とは別の場所に置く
TAG = hashlib.sha256(open('/content/set11/set11_engine.patch', 'rb').read()).hexdigest()[:10]
WHEELS = f'{SAVE}/wheels_{TAG}'
whl = glob.glob(f'{WHEELS}/swb_core-*.whl')
if not whl:
    !curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q
    os.environ['PATH'] = os.path.expanduser('~/.cargo/bin') + ':' + os.environ['PATH']
    !pip -q install 'maturin>=1.5,<2'
    !cd /content/swb-core && maturin build --release -o /content/wheels
    whl = glob.glob('/content/wheels/swb_core-*.whl')
    assert whl, 'ビルドに失敗しました。上のエラーを見てください'
    os.makedirs(WHEELS, exist_ok=True); shutil.copy(whl[0], WHEELS)
!pip -q install --force-reinstall --no-deps {whl[0]}
!python -c "import swb_core as s; s.load_bundle('{BUNDLE}'); print('エンジンの準備ができました')"
"""),
    md("## 14デッキの総当たり"),
    code("""
!cd /content/set11 && python round_robin.py --bundle {BUNDLE} --games {GAMES} --out results.json
shutil.copy('/content/set11/results.json', SAVE)
"""),
    code("""
# 相性の表。行のデッキが、列のデッキに勝った割合（%）
import json
import pandas as pd
sys.path.insert(0, '/content/set11')
import plans
R, D = json.load(open('/content/set11/results.json')), plans.load()
rank = sorted(D, key=lambda k: -R['win_rate'][k])
T = pd.DataFrame([[round(100 * R['matchups'][a][b]) if a != b else None for b in rank] for a in rank],
                 index=[D[k]['title'] for k in rank], columns=[f'{i + 1}' for i in range(len(rank))])
T.insert(0, '平均', [round(100 * R['win_rate'][k]) for k in rank])
T.index = [f'{i + 1} {t}' for i, t in enumerate(T.index)]
T.style.background_gradient(cmap='RdBu', vmin=0, vmax=100).format('{:.0f}', na_rep='')
"""),
    md("""
## 1試合を実況で見る

デッキの名前は `elf_snow` `elf_control` `royal_snow` `royal_mid` `witch_dorothy` `witch_bergent` `dragon_ramp` `dragon_crystal` `nightmare_vampy` `nightmare_revive` `bishop_eira` `bishop_deer` `nemesis_orchis` `nemesis_vizya` です。いちばん上の設定で変えてください。
"""),
    code("!cd /content/set11 && python watch.py --bundle {BUNDLE} --a {DECK_A} --b {DECK_B} --seed {SEED}"),
    md("## 動かし方とカードの一覧"),
    code("""
!cd /content/set11 && python howto.py {BUNDLE} guide.md results.json
shutil.copy('/content/set11/guide.md', SAVE)
from IPython.display import Markdown, display
display(Markdown(open('/content/set11/guide.md', encoding='utf-8').read()))
"""),
]

nb = {"cells": cells, "metadata": {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                  "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
out = HERE / "stage10_set11_colab.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(out)
