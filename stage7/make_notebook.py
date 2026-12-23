"""stage7_value_colab.ipynb を作る（探索 Bot 同士の対局で価値を学び直す、L4 で約 7 時間）。

    python -B stage7/make_notebook.py

スクリプト本体は埋め込むので、スクリプトを直したらこれを実行し直す。
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "stage3"))
from notebook_common import NOTIFY_CELL, RUN_LOGGED  # noqa: E402

NTFY_TOPIC = "swb-ppo-p2yfusaf62cz"  # 段階3〜6と同じ宛先


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


def embed(path: Path, name: str | None = None):
    return code(f"%%writefile /content/{name or path.name}\n" + path.read_text(encoding="utf-8"))


cells = [
    md("""
# 段階7：探索 Bot 同士の対局で、価値を学び直す（L4・約 7 時間）

**L4 GPU ランタイム**を選び、「ランタイム → すべてのセルを実行」を押すだけです。

ランクマの Bot は、探索の先の局面を「モデルの価値（勝てそう度）」で採点しています。いまの価値は**モデル同士**の対局で覚えたものなので、
**探索 Bot 同士**の対局の勝ち負けで学び直し、探索 Bot が実際に行き着く局面を正しく採点できるようにします。

1. **対局づくり**：土台のモデル（設定の `INIT`。空なら特化学習 `ppo/fc_focus_nmbi`、更新 88,114）を探索に入れて（価値の重み 0.5、ランクマと同じ）、両方の席を打たせます。相手デッキは特化学習と同じ配分です。
2. **学び直し**：始めたモデルの重みから、勝ち負けで価値を学びます。方策（手の選び方）は元のまま保ちます。設定をいくつか試し、別に取っておいた対局でいちばん当たるものを残します。
3. **直接対決**：「探索＋新しい価値」対「探索＋いまの価値」。デッキの持ち主も先後も入れ替えるので、**互角なら 50%** です。勝てば、次の対局づくりからその価値を使います。

`ROUND_GAMES` 局ごとに 1〜3 を繰り返し（学習にはそれまでの全対局を使う）、最後に始めたモデルとの直接対決を長めに行って、結果を通知し、ランタイムを切ります。

- 保存先は Drive `swb/value/<RUN>/`。**ほかの学習には触りません**。切れても「すべてのセルを実行」をもう一度押せば続きから。終わったあとにもう一度押すと、対局を足して学び直しを続けます。
- ランクマ用の ONNX は Drive `swb/results/stage7_*.onnx`（探索 Bot の `--value-model` にそのまま使えます）。

**見るところ**：「検証の価値誤差」が学び直す前より下がるか（下がらなければ学べていません）と、最後の直接対決が 50% をはっきり超えるか。

**注意**：Colab はタブを閉じたり PC がスリープしたりすると止まります。タブを開いたまま出かけてください。
"""),
    code("""
# 設定（必要なら変えてから「すべてのセルを実行」）
import time; T0 = time.time()
INIT = ''                 # 土台のモデル（.pt か .onnx）。混ぜたモデルを使うときは、ここにその置き場所を書くだけ
                          # 空なら ppo/fc_focus_nmbi/policy_latest.pt → models/ppo_fcplus_focus_u88114.onnx の順に探す
RUN = 'value_v1'          # 名前（Drive の value/ の下）。同じ名前なら続きから。土台を変えたら名前も変える（例 'value_mix_v1'）
MY_DECK = 'Nightmare-Champ'
TOTAL_MINUTES = 420       # 全部で使う時間（7 時間）
ROUND_GAMES = 5000        # 1 周の対局数
WORLDS, BEAM = 2, 8       # 対局づくりの探索の強さ（論文では強さより対局数が効いたので、速い 2/8）
ALPHA = 0.5               # 探索での価値の重み（ランクマと同じ。残りは手書き評価）
FOCUS_CLASSES, FOCUS_TOP, FOCUS_SHARE = '5,6', 15, 0.6   # 相手の 6 割をレート上位のナイトメア・ビショップに（特化学習と同じ）
SWEEP = '3e-5:0,1e-4:0,1e-4:0.3,3e-4:0'   # 学び直しで試す設定（学習率:探索の評価を混ぜる割合）
GATE, GATE_PAIRS = 0.51, 84      # 直接対決で新しい価値に切り替える勝率と、組数（1 組 4 局 = 336 局）
FINAL_PAIRS = 168         # 最後の直接対決（2/8、672 局）
DEEP, DEEP_MINUTES = (8, 32), 25 # 最後に深い探索（8/32）でも直接対決する時間（分）。0 で無し
REFRESH_DECKS = True      # 始めに SV AiRENA からデッキを取り直す
MY_AGENTS = 'swbai'
AUTO_DISCONNECT = True
NTFY_TOPIC = '__NTFY__'
NOTIFY_MINUTES = 60
""".replace("__NTFY__", NTFY_TOPIC)),
    code("""
# 1. マシンの確認（対局づくりは CPU の探索が律速、学習は GPU）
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
RUN_DIR, LOGS = f'{SWB}/value/{RUN}', f'{SWB}/value/logs'
for d in (f'{SWB}/wheels', f'{SWB}/results', RUN_DIR, LOGS):
    os.makedirs(d, exist_ok=True)
STAMP = time.strftime('%Y%m%d_%H%M')
STATUS_FILE, SRC = f'{LOGS}/{RUN}_status.txt', '/content'
"""),
    code("# 2b. " + NOTIFY_CELL.strip("\n") + """

# 段階7用の途中経過（state.json と、いま書いているログの最後の行）
CUR_LOG = {'path': None}
def rec_text(h):
    return (f"周 {h['round']}（{h['games']:,} 局）: 価値誤差 {h['mse_before']:.3f}→{h['mse_after']:.3f}"
            + (f"・直接対決 {h['gate']:.1%}" + ('→ 切り替え' if h['promoted'] else '→ そのまま') if h.get('gate') is not None else ''))
def status_text(train_start=None, deadline=None):
    lines = [f'経過 {hm(time.time() - T0)}' + (f'・残り {hm(deadline - time.time())}' if deadline else '')]
    try:
        stt = json.load(open(f'{RUN_DIR}/state.json'))
        lines.append(f"周 {stt['round']}・いまの価値 {stt['champion']}")
        lines += [rec_text(h) for h in stt['history'][-2:]]
    except Exception:
        pass
    if CUR_LOG['path'] and os.path.exists(CUR_LOG['path']):
        lines += [t[:200] for t in [l for l in open(CUR_LOG['path']).read().splitlines() if l.strip()][-1:]]
    return '\\n'.join(lines)
"""),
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
import swb_core; print('swb_core OK', hasattr(swb_core, 'NetServer'))
"""),
    md("## スクリプト（実行するとファイルに書き出されるだけです）"),
    code("%%writefile /content/opponent_decks.json\n" + (ROOT / "data" / "opponent_decks.json").read_text(encoding="utf-8")),
    code("%%writefile /content/train_decks.json\n" + (ROOT / "data" / "train_decks_all.json").read_text(encoding="utf-8")),
    code("%%writefile /content/cards.json\n" + (ROOT / "data" / "cards.json").read_text(encoding="utf-8")),
    embed(ROOT / "stage5" / "make_ranked_decks.py"),
    embed(ROOT / "stage6" / "make_focus_decks.py"),
    embed(ROOT / "stage2" / "train_bc.py"),
    embed(ROOT / "stage4" / "exit_common.py"),
    embed(ROOT / "stage4" / "gen_exit.py"),
    embed(ROOT / "stage4" / "eval_exit.py"),
    embed(HERE / "train_value.py"),
    code("""
# 5. 始めるモデルと相手デッキ（最初の 1 回だけ決めて RUN のフォルダに残す。続きからのときは同じものを使う）
import torch
from pathlib import Path
sys.path.insert(0, '/content')
from exit_common import load_model, policy_ckpt, atomic_save
START, CHAMP, DECKS_JSON, state_path = (f'{RUN_DIR}/{x}' for x in ('start.pt', 'champion.pt', 'train_decks.json', 'state.json'))

def save_state():
    json.dump(state, open(state_path + '.tmp', 'w'), ensure_ascii=False, indent=1)
    os.replace(state_path + '.tmp', state_path)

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

if os.path.exists(state_path):
    state = json.load(open(state_path))
    if INIT and INIT != state['init']:
        raise SystemExit(f"RUN = '{RUN}' は別の土台（{state['init']}）で始めた学習です。土台を変えるときは RUN も新しい名前にしてください")
    print('続きから:', json.dumps(state, ensure_ascii=False))
else:
    if not INIT:
        INIT = next((p for p in (f'{SWB}/ppo/fc_focus_nmbi/policy_latest.pt', f'{SWB}/models/ppo_fcplus_focus_u88114.onnx') if os.path.exists(p)), '')
    if not INIT or not os.path.exists(INIT):
        raise SystemExit('始めるモデルが見つかりません。INIT に policy_latest.pt か ppo_fcplus_focus_u88114.onnx の置き場所を書いてください')
    upd = torch.load(INIT, map_location='cpu', weights_only=False).get('update') if INIT.endswith('.pt') else None
    net = load_model(INIT)
    for p in (START, CHAMP):
        atomic_save(policy_ckpt(net, {'source': INIT, 'update': upd or 0}), Path(p))
    state = {'round': 1, 'champion': 'start', 'init': INIT, 'init_update': upd, 'history': []}
    save_state()
    print('始めるモデル:', INIT, f'（更新 {upd:,} 回）' if upd else '')
"""),
    md("## 周回（対局づくり → 学び直し → 直接対決）と、最後の直接対決"),
    code(RUN_LOGGED.strip("\n") + """

DEADLINE = T0 + TOTAL_MINUTES * 60
CORE = ['--core', '/content/swb-core', '--my-deck', MY_DECK, '--alpha', str(ALPHA)]
FINAL_MIN = 20 + (DEEP_MINUTES + 5 if DEEP_MINUTES else 0)   # 最後の直接対決に残す時間
ROUND_MIN = 20                                              # 学び直しと直接対決に残す時間
left_min = lambda: (DEADLINE - time.time()) / 60

def run(name, cmd):
    CUR_LOG['path'] = f'{LOGS}/{RUN}_{name}_{STAMP}.log'
    return run_logged([sys.executable, '-B'] + cmd, CUR_LOG['path'])

def duel(name, a, b, pairs, search, minutes, out):
    rc = run(name, ['eval_exit.py', *CORE, '--decks', '/content/opponent_decks.json', '--a', a, '--b', b, '--swap-decks', '1', '--pairs', str(pairs),
                    '--worlds', str(search[0]), '--beam', str(search[1]), '--max-minutes', f'{minutes:.0f}', '--seed', str(1000 * int(time.time() // 60) % 10**9), '--out', out])
    return json.load(open(out)) if rc == 0 and os.path.exists(out) else None

def count_games(d):
    import numpy as np
    n = 0
    for f in glob.glob(f'{d}/shard_*.npz'):
        if not f.endswith('.tmp.npz'):
            try:
                with np.load(f) as z:
                    n += int(z['n_games'])
            except Exception:
                pass
    return n

gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'GPU なし'
notify(f'{RUN} 開始（段階7・Colab）', f"周 {state['round']} から｜{hm(TOTAL_MINUTES * 60)}｜CPU {os.cpu_count()} コア・{gpu}", ['rocket'])
stop, final, last_cand = None, {}, None
with Reporter(DEADLINE):
    while stop is None:
        k = state['round']
        rd = f'{RUN_DIR}/round_{k:03d}'
        os.makedirs(f'{rd}/data', exist_ok=True)
        before = count_games(f'{rd}/data')
        budget = left_min() - FINAL_MIN - ROUND_MIN
        if budget > 10 and before < ROUND_GAMES:
            rc = run(f'gen{k:03d}', ['gen_exit.py', *CORE, '--decks', DECKS_JSON, '--deck-weighting', 'uniform', '--boost', BOOST, '--record-all', '1',
                                     '--model', CHAMP, '--out', f'{rd}/data', '--target-games', str(ROUND_GAMES), '--max-minutes', f'{budget:.0f}',
                                     '--worlds', str(WORLDS), '--beam', str(BEAM), '--seed', str(k)])
            if rc != 0:
                stop = f'対局づくりが失敗（終了コード {rc}）'; break
        have = count_games(f'{rd}/data')
        full = have >= ROUND_GAMES
        if not full and have < 500:
            stop = f'時間切れ（周 {k} の対局は {have:,} 局。次回この続きから）'; break
        rounds = [f'{RUN_DIR}/round_{j:03d}/data' for j in range(1, k + 1)]
        rc = run(f'train{k:03d}', ['train_value.py', '--data', ','.join(rounds), '--init', START, '--out', f'{rd}/train', '--sweep', SWEEP])
        if rc != 0:
            stop = f'学び直しが失敗（終了コード {rc}）'; break
        res = json.load(open(f'{rd}/train/result.json'))
        cand = f'{rd}/train/best.pt'
        rec = {'round': k, 'games': sum(res['games'].values()), 'mse_before': res['before']['mse'], 'mse_after': res['after']['mse'],
               'gate': None, 'promoted': False, 'against': state['champion']}
        if res['improved']:
            last_cand = cand
            g = duel(f'gate{k:03d}', cand, CHAMP, GATE_PAIRS, (WORLDS, BEAM), 15, f'{rd}/gate.json')
            if g and g['games']:
                rec.update(gate=g['win_rate'], gate_games=g['games'], promoted=g['win_rate'] >= GATE)
                if rec['promoted']:
                    shutil.copyfile(cand, CHAMP + '.tmp'); os.replace(CHAMP + '.tmp', CHAMP)
                    state['champion'] = f'round_{k:03d}'
        state['history'] = [h for h in state['history'] if h['round'] != k] + [rec]
        if full:
            state['round'] = k + 1   # 途中までの周は、次回の実行で対局を足して学び直す
        save_state()
        notify(f'{RUN} 周 {k} 完了', rec_text(rec), ['white_check_mark' if rec['promoted'] else 'repeat'])
        if left_min() - FINAL_MIN - ROUND_MIN < 30:
            stop = '予定の時間まで回した'
    # 最後の直接対決：切り替わった価値（無ければ最後に学んだ価値）対 始めたモデル
    best = CHAMP if state['champion'] != 'start' else last_cand
    if best:
        final['name'] = state['champion'] if best == CHAMP else '最後に学んだ価値（切り替えの基準には届かず）'
        r = duel('final', best, START, FINAL_PAIRS, (WORLDS, BEAM), 18, '/content/final.json')
        if r:
            final[f'{WORLDS}/{BEAM}'] = {x: r[x] for x in ('win_rate', 'stderr', 'games', 'by_class')}
        if DEEP_MINUTES:
            r = duel('final_deep', best, START, 1000, DEEP, DEEP_MINUTES, '/content/final_deep.json')
            if r:
                final[f'{DEEP[0]}/{DEEP[1]}'] = {x: r[x] for x in ('win_rate', 'stderr', 'games', 'by_class')}
"""),
    md("## まとめ（Drive に保存して表示。この出力を貼って返してください）。そのあとランタイムを切る"),
    code("""
try:
    from exit_common import export_onnx
    summary = {'run': RUN, 'stopped': stop, 'init': state['init'], 'champion': state['champion'], 'history': state['history'], 'final_vs_start': final}
    if best:
        onnx_path = f"{SWB}/results/stage7_{RUN}_{state['champion'] if best == CHAMP else 'candidate'}_{STAMP}.onnx"
        export_onnx(load_model(best), '/content/value.onnx')
        shutil.copyfile('/content/value.onnx', onnx_path)
        summary['onnx'] = onnx_path
    path = f'{SWB}/results/stage7_{RUN}_{STAMP}.json'
    json.dump(summary, open(path, 'w'), ensure_ascii=False, indent=2)
    print(path); print(json.dumps(summary, ensure_ascii=False, indent=1))
    CUR_LOG['path'] = None
    text = f'{stop}\\n' + '\\n'.join(f"始めたモデルとの直接対決 {s}: {r['win_rate']:.1%} ± {r['stderr']:.1%}（{r['games']} 局、互角なら 50%）"
                                   for s, r in final.items() if s != 'name') + '\\n' + status_text()
    write_status('止めました', text)
    notify(f'{RUN} 終わりました（段階7・Colab）', text, ['checkered_flag'])
except Exception as e:
    notify(f'{RUN} まとめで失敗（段階7・Colab）', f'{type(e).__name__}: {e}', ['warning'])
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
out = HERE / "stage7_value_colab.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(out)
