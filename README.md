# swb-ai

Shadowverse: Worlds Beyond の対戦AI（SV AiRENA 向け）。公式の対戦では使わない。

- シミュレータ: [swb-core](https://github.com/SZBAI/swb-core) 2.1.0-rc.3（コミット f6b67e8、MIT）
- 自分側のデッキ: ネメシス40枚（SV AiRENA 1位 Nemesis-Champ と同じ構成）
- 学習: Google Colab Pro（L4）で Python + PyTorch（BC → PPO）
- 推論・SV AiRENA 接続・ルールベース Bot: C#（ONNX Runtime）

## stage0/ 速度計測（2026-12-17）

| 構成 | スレッド | 試合/秒 |
| --- | --- | --- |
| L4・CPU のみ | 12 | 2,388 |
| L4・GPU 方策込み（4,096 環境） | 12 | 1,888 |

律速は CPU 側の対局。Colab では `stage0/stage0_colab.ipynb` をそのまま実行する。
API キーなどの秘密情報はリポジトリに入れず、環境変数で渡す。

## speed/ 自己対戦の高速化

CPU の対局と GPU の推論を重ねるループと、その計測ノートブック。詳細は `speed/README.md`。
