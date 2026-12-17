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

## 段階1：ルールベース Bot と SV AiRENA 接続（2026-12-17）

C# の実装と使い方は [csharp/README.md](csharp/README.md)。

- `csharp/`：ルールベース Bot、SV AiRENA 接続エージェント（`swbai setup` / `swbai play`）、単体テスト
- `selfplay/harness.py`：swb-core で Bot 同士を対戦させる評価ハーネス（C# の Bot は標準入出力でつなぐ）
- `data/cards.json`：swb-core のカードデータから作ったコスト・種別・攻撃力・体力の表（`selfplay/make_cards.py`）

swb-core のネメシスミラーで RuleBot はランダムに 99.1%（1,000局）勝ち越し。

## 段階2：BC（模倣学習）の準備（2026-12-17）

[stage2/README.md](stage2/README.md)。Colab では `stage2/stage2_colab.ipynb` を実行する（棋譜づくりは CPU、学習は L4、Drive に保存・再開）。
教師は swb-core 付属の探索 Bot（RuleBot に 30戦全勝）。`selfplay/harness.py` も `--bot-a teacher:2:8` で探索 Bot を使える。
