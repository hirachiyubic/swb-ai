# SV AiRENA の公開リプレイを学習データにする（試作）

上位エージェントの対局は `GET /api/agents/{agentId}/games` と `GET /api/games/{gameId}/spectate` でキーなしに取れる（両者の手札つき）。

1. `harvest.py 30 0` / `harvest.py 30 1` … ランキング上位30体の対局リプレイを `/tmp/harv/games/` に gzip で保存（`/tmp/harv/top30.json` が要る。間隔をあけて取得）
2. `build_dataset.py 100` … リプレイの各手を swb-core の局面に組み立て直し（C# の LiveSpecBuilder 経由）、合法手と照合して `shard_*.npz`（obs・mask・action・outcome・rating）に書き出す。stage2/train_bc.py でそのまま読める
3. 照合率は約97%（2,000局で約15万手）

2026-12-19 の試験結果: 約1,850局（13万手、全クラス混在）で BC を学習すると、ナイトメアでルールBotに 48〜59%、探索Botに 10.5%。
探索 Bot の棋譜で学習した BC（86%）や PPO（91%）より弱く、このままでは手本データとしての効果は薄い。
