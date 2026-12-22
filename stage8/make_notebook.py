"""stage8_turns_colab.ipynb を作る（リーサルと脅威を織り込んで、ターンの終わり方の優劣を学ぶ、L4 で約 3 時間）。

    python -B stage8/make_notebook.py

スクリプト本体は埋め込むので、スクリプトを直したらこれを実行し直す。
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "stage3"))
from notebook_common import NOTIFY_CELL, RUN_LOGGED  # noqa: E402

NTFY_TOPIC = "swb-ppo-p2yfusaf62cz"  # 段階3〜7と同じ宛先


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


def embed(path: Path, name: str | None = None):
    return code(f"%%writefile /content/{name or path.name}\n" + path.read_text(encoding="utf-8"))


cells = [
    md("""
# 段階8：ターンの終わり方の優劣を、リーサルと脅威こみで学ぶ（L4・約 3 時間）

**L4 GPU ランタイム**を選び、「ランタイム → すべてのセルを実行」を押すだけです。

前回（段階7）は「この局面は勝てそうか」を学び直し、勝敗の予測は良くなりましたが、打つ手はほとんど変わりませんでした。
探索が手を選ぶときに使うのは、**同じ手番の終わり方どうしの差**です。今回はその差を直接測って学びます。

1. **終わり方を比べる**（約 2 時間）：探索 Bot の対局から手番を抜き出し、同じ手番を最大 5 通りの終わり方で終え、それぞれを 32 回ずつ最後まで打ちます。
   手番の初めに、相手の体力が 12 以下なら**リーサルを計算**し、倒し切れるなら勝ちにします。相手に倒される終わり方（**脅威の見落とし**）は、そのまま低い点になります。
2. **学び直し**（数分）：土台のモデルの重みから、終わり方の点と、同じ手番の中での差を合わせます。手の選び方（方策）は元のまま保ちます。
3. **直接対決**（約 40 分）：「探索＋新しい価値」対「探索＋土台の価値」。デッキの持ち主も先後も入れ替えるので、**互角なら 50%** です。

- 保存先は Drive `swb/turns/<RUN>/`。**ほかの学習には触りません**。切れても「すべてのセルを実行」をもう一度押せば続きから。終わったあとにもう一度押すと、比べる手番を足して学び直します。
- 新しい ONNX は Drive `swb/results/stage8_*.onnx`（探索 Bot の `--value-model` にそのまま使えます）。

**見るところ**：学び直しの「差の相関」と「終わり方の選び方の改善」がプラスか、最後の直接対決が 50% をはっきり超えるか。超えなければランクマには使いません。

**注意**：Colab はタブを閉じたり PC がスリープしたりすると止まります。タブを開いたまま出かけてください。
"""),
    code("""
# 設定（必要なら変えてから「すべてのセルを実行」）
import time; T0 = time.time()
INIT = ''                 # 土台のモデル（.pt か .onnx）。空なら ppo/fc_focus_nmbi/policy_latest.pt → models/ppo_fcplus_focus_u88114.onnx の順に探す
RUN = 'turns_v1'          # 名前（Drive の turns/ の下）。同じ名前なら続きから。土台を変えたら名前も変える
MY_DECK = 'Nightmare-Champ'
TOTAL_MINUTES = 180       # 全部で使う時間（3 時間）
DUEL_MINUTES = 38         # 最後の直接対決に使う時間
TRAIN_MIN = 10            # 学び直しに残す時間
SIBLINGS, ROLLOUTS = 5, 32       # 比べる終わり方の数と、それぞれを最後まで打つ回数
LETHAL_NODES = 300        # 手番ごとのリーサル計算の予算
WORLDS, BEAM, ALPHA = 2, 8, 0.5  # 探索の強さと価値の重み（α はランクマと同じ）
FOCUS_CLASSES, FOCUS_TOP, FOCUS_SHARE = '5,6', 15, 0.6   # 相手の 6 割をレート上位のナイトメア・ビショップに（特化学習と同じ）
REFRESH_DECKS = True      # 始めに SV AiRENA からデッキを取り直す
MY_AGENTS = 'swbai'
AUTO_DISCONNECT = True
NTFY_TOPIC = '__NTFY__'
NOTIFY_MINUTES = 60
""".replace("__NTFY__", NTFY_TOPIC)),
    code("""
# 1. マシンの確認（対局は CPU、方策の計算と学習は GPU）
import os, sys, subprocess
!nproc; free -g | head -2
!nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo "GPU なし"
if os.cpu_count() < 8:
    raise SystemExit(f'CPU が {os.cpu_count()} コアしかありません。「ランタイム → ランタイムのタイプを変更」で L4 を選び直してください')
"""),
    code("""
# 2. Google Drive をつなぐ
from google.colab import drive
drive.mount('/content/drive')
import glob, json, shutil
SWB = '/content/drive/MyDrive/swb'
RUN_DIR, LOGS = f'{SWB}/turns/{RUN}', f'{SWB}/turns/logs'
for d in (f'{SWB}/wheels/stage8', f'{SWB}/results', f'{RUN_DIR}/data', LOGS):
    os.makedirs(d, exist_ok=True)
STAMP = time.strftime('%Y%m%d_%H%M')
STATUS_FILE, SRC = f'{LOGS}/{RUN}_status.txt', '/content'
"""),
    code("# 2b. " + NOTIFY_CELL.strip("\n") + """

# 段階8用の途中経過（いま書いているログの最後の行）
CUR_LOG = {'path': None}
def status_text(train_start=None, deadline=None):
    lines = [f'経過 {hm(time.time() - T0)}' + (f'・残り {hm(deadline - time.time())}' if deadline else '')]
    if CUR_LOG['path'] and os.path.exists(CUR_LOG['path']):
        lines += [t[:220] for t in [l for l in open(CUR_LOG['path']).read().splitlines() if l.strip()][-1:]]
    return '\\n'.join(lines)
"""),
    md("## スクリプト（実行するとファイルに書き出されるだけです）"),
    code("%%writefile /content/opponent_decks.json\n" + (ROOT / "data" / "opponent_decks.json").read_text(encoding="utf-8")),
    code("%%writefile /content/train_decks.json\n" + (ROOT / "data" / "train_decks_all.json").read_text(encoding="utf-8")),
    code("%%writefile /content/cards.json\n" + (ROOT / "data" / "cards.json").read_text(encoding="utf-8")),
    embed(HERE / "rollouts.rs"),
    embed(HERE / "patch_core.py"),
    embed(ROOT / "stage5" / "make_ranked_decks.py"),
    embed(ROOT / "stage6" / "make_focus_decks.py"),
    embed(ROOT / "stage2" / "train_bc.py"),
    embed(ROOT / "stage4" / "exit_common.py"),
    embed(ROOT / "stage4" / "eval_exit.py"),
    embed(HERE / "gen_turns.py"),
    embed(HERE / "train_turns.py"),
    code("""
# 3. swb-core を固定コミットで取得し、まとめ打ちの部品を足してビルドする（初回だけ数分。できた wheel は Drive の wheels/stage8 に残す）
import hashlib
COMMIT = 'f6b67e82b28889f0355bb3f59b647ba340b7bbc5'
!rm -rf /content/swb-core && git clone -q https://github.com/SZBAI/swb-core /content/swb-core
!cd /content/swb-core && git checkout -q {COMMIT} && git log -1 --format='%H %ad'
WHEELS = f"{SWB}/wheels/stage8/{hashlib.sha256(open('/content/rollouts.rs', 'rb').read()).hexdigest()[:12]}"   # 部品を直したら作り直す
whl = sorted(glob.glob(f'{WHEELS}/swb_core-*.whl'))
if not whl:
    !curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q
    os.environ['PATH'] = os.path.expanduser('~/.cargo/bin') + ':' + os.environ['PATH']
    !pip -q install 'maturin>=1.5,<2'
    !cd /content && python -B patch_core.py /content/swb-core rollouts.rs && cd swb-core && maturin build --release -o /content/whl8 2>&1 | tail -3
    built = sorted(glob.glob('/content/whl8/swb_core-*.whl'))
    if not built:
        raise SystemExit('swb-core のビルドに失敗しました（上のエラーを見てください）')
    os.makedirs(WHEELS, exist_ok=True)
    shutil.copy(built[-1], WHEELS)
    whl = built
!pip -q install --force-reinstall --no-deps {whl[-1]}
!pip -q install onnx onnxruntime
import swb_core; print('swb_core OK', hasattr(swb_core, 'Rollouts'))
if not hasattr(swb_core, 'Rollouts'):
    raise SystemExit('まとめ打ちの部品が入っていません。「ランタイム → セッションを再起動してすべて実行」を試してください')
"""),
    code("""
# 4. 土台のモデルと相手デッキ（最初の 1 回だけ決めて RUN のフォルダに残す。続きからのときは同じものを使う）
import torch
from pathlib import Path
sys.path.insert(0, '/content')
from exit_common import load_model, policy_ckpt, atomic_save
START, DECKS_JSON, INFO = (f'{RUN_DIR}/{x}' for x in ('start.pt', 'train_decks.json', 'info.json'))
if not os.path.exists(DECKS_JSON):
    if REFRESH_DECKS:
        rc = subprocess.run([sys.executable, '-B', 'make_ranked_decks.py', '--agents', MY_AGENTS, '--base', 'opponent_decks.json',
                             '--cards', 'cards.json', '--leaderboard-top', '5000', '--out', 'train_decks_new.json'], cwd='/content').returncode
        if rc == 0:
            os.replace('/content/train_decks_new.json', '/content/train_decks.json')
        else:
            print('取り直せなかったので、埋め込みの一覧を使います')
    if subprocess.run([sys.executable, '-B', 'make_focus_decks.py', '--decks', 'train_decks.json', '--cards', 'cards.json', '--classes', FOCUS_CLASSES,
                       '--top', str(FOCUS_TOP), '--share', str(FOCUS_SHARE), '--my-deck', MY_DECK, '--out', 'train_decks_focus.json'], cwd='/content').returncode != 0:
        raise SystemExit('相手デッキの一覧を作れませんでした（上のエラーを見てください）')
    shutil.copyfile('/content/train_decks_focus.json', DECKS_JSON)
BOOST = json.load(open(DECKS_JSON))['class_boost'].replace(',', ';')
if os.path.exists(INFO):
    info = json.load(open(INFO))
    if INIT and INIT != info['init']:
        raise SystemExit(f"RUN = '{RUN}' は別の土台（{info['init']}）で始めたものです。土台を変えるときは RUN も新しい名前にしてください")
    print('続きから。土台:', info['init'])
else:
    if not INIT:
        INIT = next((p for p in (f'{SWB}/ppo/fc_focus_nmbi/policy_latest.pt', f'{SWB}/models/ppo_fcplus_focus_u88114.onnx') if os.path.exists(p)), '')
    if not INIT or not os.path.exists(INIT):
        raise SystemExit('土台のモデルが見つかりません。INIT に policy_latest.pt か ppo_fcplus_focus_u88114.onnx の置き場所を書いてください')
    upd = torch.load(INIT, map_location='cpu', weights_only=False).get('update') if INIT.endswith('.pt') else None
    atomic_save(policy_ckpt(load_model(INIT), {'source': INIT, 'update': upd or 0}), Path(START))
    info = {'init': INIT, 'init_update': upd}
    json.dump(info, open(INFO, 'w'), ensure_ascii=False)
    print('土台のモデル:', INIT, f'（更新 {upd:,} 回）' if upd else '')
"""),
    md("## 終わり方を比べる → 学び直し → 直接対決"),
    code(RUN_LOGGED.strip("\n") + """

DEADLINE = T0 + TOTAL_MINUTES * 60
left_min = lambda: (DEADLINE - time.time()) / 60
def run(name, cmd):
    CUR_LOG['path'] = f'{LOGS}/{RUN}_{name}_{STAMP}.log'
    return run_logged([sys.executable, '-B'] + cmd, CUR_LOG['path'])

gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'GPU なし'
notify(f'{RUN} 開始（段階8・Colab）', f"{hm(TOTAL_MINUTES * 60)}｜CPU {os.cpu_count()} コア・{gpu}", ['rocket'])
stop, res, duel = '最後まで回した', None, None
with Reporter(DEADLINE):
    gen_minutes = left_min() - DUEL_MINUTES - TRAIN_MIN - 4
    rc = 0
    if gen_minutes > 2:
        rc = run('gen', ['gen_turns.py', '--core', '/content/swb-core', '--model', START, '--out', f'{RUN_DIR}/data', '--decks', DECKS_JSON, '--my-deck', MY_DECK,
                         '--boost', BOOST, '--alpha', str(ALPHA), '--worlds', str(WORLDS), '--beam', str(BEAM), '--siblings', str(SIBLINGS),
                         '--rollouts', str(ROLLOUTS), '--lethal-nodes', str(LETHAL_NODES), '--max-minutes', f'{gen_minutes:.0f}'])
    if rc != 0:
        stop = f'終わり方の比較が失敗（終了コード {rc}）'
    if glob.glob(f'{RUN_DIR}/data/shard_*.npz'):   # 途中で止まっても、たまったぶんで学ぶ
        rc = run('train', ['train_turns.py', '--data', f'{RUN_DIR}/data', '--init', START, '--out', f'{RUN_DIR}/train'])
        if rc != 0:
            stop = f'学び直しが失敗（終了コード {rc}）'
        else:
            res = json.load(open(f'{RUN_DIR}/train/result.json'))
            notify(f'{RUN} 学び直し完了', f"差の相関 {res['before']['diff_corr']:.3f}→{res['after']['diff_corr']:.3f}・選び方の改善 {res['pick_gain']:+.4f} ± {res['pick_gain_se']:.4f}", ['brain'])
            if res['improved']:
                rc = run('duel', ['eval_exit.py', '--core', '/content/swb-core', '--my-deck', MY_DECK, '--alpha', str(ALPHA), '--decks', '/content/opponent_decks.json',
                                  '--a', f'{RUN_DIR}/train/best.pt', '--b', START, '--swap-decks', '1', '--pairs', '100000', '--worlds', str(WORLDS), '--beam', str(BEAM),
                                  '--max-minutes', f'{max(DUEL_MINUTES * 0.5, left_min() - 3):.1f}', '--seed', str(int(time.time()) % 10**8), '--out', '/content/duel.json'])
                if rc == 0:
                    duel = json.load(open('/content/duel.json'))
                else:
                    stop = f'直接対決が失敗（終了コード {rc}）'
            else:
                stop = '測った手番では土台より良くならなかったので、直接対決は省いた'
"""),
    md("## まとめ（Drive に保存して表示。この出力を貼って返してください）。そのあとランタイムを切る"),
    code("""
try:
    summary = {'run': RUN, 'stopped': stop, **info, 'train': {k: res[k] for k in ('positions', 'before', 'after', 'improved', 'by_scene', 'pick_gain', 'pick_gain_se', 'bot_pick', 'best_possible')} if res else None,
               'gen': read_jsonl(f'{RUN_DIR}/data/gen_runs.jsonl', last=1),
               'duel_vs_start': {k: duel[k] for k in ('win_rate', 'stderr', 'games', 'seat0', 'seat1', 'by_class', 'search', 'alpha')} if duel else None}
    text = stop
    if duel:
        lo = duel['win_rate'] - 2 * duel['stderr']
        summary['verdict'] = '強くなった' if lo > 0.5 else ('弱くなった' if duel['win_rate'] + 2 * duel['stderr'] < 0.5 else '差は見えない')
        summary['onnx'] = f'{SWB}/results/stage8_{RUN}_{STAMP}.onnx'
        shutil.copyfile(f'{RUN_DIR}/train/policy.onnx', summary['onnx'])
        text += f"\\n直接対決 {duel['win_rate']:.1%} ± {duel['stderr']:.1%}（{duel['games']} 局、互角なら 50%）→ {summary['verdict']}"
    path = f'{SWB}/results/stage8_{RUN}_{STAMP}.json'
    json.dump(summary, open(path, 'w'), ensure_ascii=False, indent=2)
    print(path); print(json.dumps(summary, ensure_ascii=False, indent=1))
    CUR_LOG['path'] = None
    write_status('終わりました', text)
    notify(f'{RUN} 終わりました（段階8・Colab）', text, ['checkered_flag'])
except Exception as e:
    notify(f'{RUN} まとめで失敗（段階8・Colab）', f'{type(e).__name__}: {e}', ['warning'])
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
out = HERE / "stage8_turns_colab.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(out)
