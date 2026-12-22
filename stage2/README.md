# 段階2：BC（模倣学習）

**全対面を放置で回すなら `stage2_all_colab.ipynb`**（L4 で「すべてのセルを実行」→ 棋譜づくり `GEN_HOURS` 時間 → 学習 → 21デッキ相手の評価、ログは Drive の `bc/logs/`）。
相手デッキは `data/opponent_decks.json`（`make_opponent_decks.py` で SV AiRENA の公開ランキング上位から 7 クラス×3 デッキを選ぶ。2026-12-18 取得）。

ネメシスミラーだけなら `stage2_colab.ipynb` を開いて上から実行します（棋譜づくりは CPU ランタイム、学習は L4）。
結果は Drive の `MyDrive/swb/bc/`（`data/` に棋譜、`ckpt/` に重みと ONNX）に保存され、切れても続きから再開します。

| ファイル | 中身 |
| --- | --- |
| `gen_bc.py` | swb-core 付属の探索 Bot（Teacher、worlds=2・beam=8）同士のネメシスミラーで棋譜を作る。100局ごとに `shard_*.npz` |
| `train_bc.py` | V4 観察 → 112 行動ロジット＋価値の MLP（約 2.4M パラメータ）を学習。`last.pt` から再開、`best.pt` と `bc_policy.onnx` を保存 |
| `eval_bc.py` | 学習した方策（Greedy）をランダム・Teacher と先後入れ替えで対戦させる |
| `make_notebook.py` | 上の3本を埋め込んだ `stage2_colab.ipynb` を作り直す（スクリプトを直したら実行） |

## 教師を Teacher にした理由（2026-12-17、開発用コンテナで計測）

| 対戦（ネメシスミラー、先後入れ替え） | 局数 | 結果 | 教師側の1手 |
| --- | --- | --- | --- |
| Teacher（既定 worlds=6・beam=24）対 RuleBot | 20 | 20勝0敗 | 中央値 132 ms |
| Teacher（worlds=2・beam=8）対 RuleBot | 30 | 30勝0敗 | 中央値 35 ms |

軽い設定でも RuleBot に全勝したので、棋譜づくりはこの設定にしています。Teacher は相手の手札を見ません（公開情報とクラスの候補カードから推定）。

## 動作確認（開発用コンテナ、4コア）

- 棋譜づくり：12局で 1,290 局面、約 5.2 万局面/時（1局あたり約 100 局面）
- 学習：再開と ONNX 書き出しを確認（ONNX と PyTorch の出力差 1e-6 未満）
- この 1,290 局面だけで学習した方策でも、ランダムに 9勝1敗。Teacher には 0勝10敗（データ量が足りない段階）
