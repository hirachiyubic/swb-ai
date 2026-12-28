# 段階18：Transformer を、CPU だけの機械を何台も並べて鍛える

段階16・17 の Transformer（`tokennet.py`）の自己対戦 PPO を、GPU なしで進める。作業役（1 台に 1 つ）が対局と学習をして重みの差分を共有フォルダに置き、まとめ役が平均して配り直す。

| ファイル | 中身 |
|---|---|
| `trunk.c`・`fasttrunk.py` | 本体 3 層の順方向と**逆方向**を C で計算し、PyTorch の微分につなぐ。AMX-BF16 があれば使い、なければ AVX-512 |
| `fasttoken.c`・`fastpolicy.py` | 手を選ぶとき（微分なし）の計算。カードごとの結果を使い回す（段階16 の先読み用を、bf16 の命令がない CPU でも動くようにした） |
| `worker.py`・`merge.py` | 作業役・まとめ役。`common.py` は共通の部品、`share.py` は受け渡し |
| `init_run.py` | 設定（`config.json`）と、はじめのモデルを作る |
| `run.py` | 準備・開始・再開・見守りを 1 コマンドで。9.5 分で戻り、学習は裏で動き続ける |
| `evaluate.py` | 強さの測定 |
| `check_trunk.py` | C の答えと勾配が PyTorch と同じかの確認と、速さの測定 |

ほかのファイル（`train_token.py` など）と `focus_*.json` は段階16・17 のまま。`sh build.sh` で .so を作る（gcc 13 以上）。

## 使い方

    python -B init_run.py --root /mnt/project-files/cpu_token/nm6 --start v4.pt
    python3 /mnt/project-files/cpu_token/code/run.py --merge       # 1 台だけ
    python3 /mnt/project-files/cpu_token/code/run.py --worker N    # 台ごとに別の番号

「終わりました」が出るまで、同じコマンドをくり返す。途中でやめるときは、RUN/stop という空のファイルを置く。

## いくつものデッキを順番に学習する（各クラスのメタデッキ、2026-12-28）

| ファイル | 中身 |
|---|---|
| `line.py` | `queue.json` の順に 1 デッキずつ学習し、終わったら次へ移る。中で `run.py` を使う。同じコマンドをくり返すだけ |
| `measure.py` | 学習前・4,000 万局面・最後のモデルを 6,000 局ずつ測る（まとめ役の機械で裏で動く） |
| `meta/` | ランキングと公開対戦の集計。`get.py` → `an.py` → `seg.py` → `meta3.py`（使用率と相性）→ `mkfocus3.py`（`focus_*.json` を作る）。パスは固定の使い捨てに近いもの |

    python3 /mnt/project-files/cpu_token_classes/code/line.py --merge       # 1 台だけ
    python3 /mnt/project-files/cpu_token_classes/code/line.py --worker N

- `queue.json` は `[{"deck": "nemesis_doll", "start": "v3.pt", "set": ["goal_samples=1e8"]}, ...]`。途中で足せる。結果は `runs/デッキ/`（`steps/` に重み、`eval.jsonl` に強さ）。
- 練習相手は nm6・v4・v3・全結合と、先に終わったデッキのモデル。はじめの価値ネットは nm6 の最後のもの（`critic_nm6.pt`）。
- 相手のデッキは、12/26 以降にレート 1500 以上の人が実際に使った回数のまま（人形ネメシスの上乗せはしない）。
- はじめに各デッキを v3・nm6 に持たせて、強いほうから始める（先読みなし、相手は v4、各 600 局、種 31、± 2 ポイント）。

| デッキ | nm6 | v3 |
|---|---|---|
| witch_chimera | 22.3% | 27.7% |
| witch_spell | 35.7% | 39.5% |
| witch_spell2 | 36.2% | 40.7% |
| nemesis_doll | 55.7% | 59.8% |
| bishop_amulet | 9.3% | 10.2% |
| bishop_amulet2 | 15.3% | 15.3% |
| dragon_face | 48.0% | 49.2% |
| royal_enhance | 42.5% | 46.3% |
| royal_pirate | 30.5% | 32.2% |
| elf_dust | 17.7% | 19.7% |
| elf_tempo | 50.3% | 54.5% |
| nightmare_aggro | 46.0% | 43.8% |
| dragon_ramp | 40.5% | 41.2% |
| nm6_now | 58.5% | 50.5% |
| bishop_rabbit | 46.8% | 48.2% |
