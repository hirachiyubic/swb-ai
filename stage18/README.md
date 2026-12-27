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
