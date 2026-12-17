# C# 側（段階1：ルールベース Bot と SV AiRENA 接続）

.NET 8。`dotnet test` で単体テスト（24件）が通ることを確認済み。

| プロジェクト | 中身 |
| --- | --- |
| `src/SwbAi.Core` | 局面モデル（`GameView` / `Candidate`）、`RuleBot`・`RandomBot`、カード表、swb-core の JSON からの変換 |
| `src/SwbAi.Arena` | SV AiRENA API クライアント、state ⇔ Bot 入力の変換、対局ループ（`ArenaRunner`） |
| `src/SwbAi.Cli` | コマンド `swbai`（setup / agents / play / stdio） |
| `tests/SwbAi.Tests` | xUnit。SV AiRENA は偽サーバーで、swb-core は実際に採取したメッセージで検証 |

## ルールベース Bot の手順

1手ごとに局面と合法手だけを見て、次の優先順で決めます（状態は持たない）。

1. マリガン：コスト3以下を残し、4以上を返す
2. リーサル：顔を殴れるフォロワーの合計打点が相手体力以上なら顔。足りなければ疾走の展開か進化（+2/+2、超進化 +3/+3）で届くか確かめる
3. 展開：手札1枚につき1つの出し方（通常・エンハンス・アクセラレート・結晶）を選び、PP 内で使うコストの合計が最大になる組を探して、重いカードから出す
4. 進化：有利交換が増えるフォロワーを優先して進化。超進化は進化より後回し
5. 攻撃：一方的に取れる交換（守護・脅威度の高い相手を優先）＞ 顔。相手体力8以下では顔を重く見る
6. アミュレットの起動 → ターン終了。融合は使わない
7. 効果の対象：相手フォロワーなら脅威度が最大のもの、手札なら最も軽いもの、SV AiRENA の番号だけの選択は先頭

swb-core のネメシス40枚ミラーでの成績（2026-12-17、`selfplay/harness.py`、先後入れ替え）：

| 対戦 | 局数 | 勝率 | 先攻での勝ち / 後攻での勝ち |
| --- | --- | --- | --- |
| RuleBot 対 ランダム | 1,000 | 99.1% | 495 / 496 |
| RuleBot 対 RuleBot | 400 | 50.0% | 104 / 96 |

1手の判断は中央値 0.3 ミリ秒。

## SV AiRENA で動かす（手元の PC）

API キーは環境変数で渡し、リポジトリには入れません。

```bash
cd csharp
dotnet build -c Release src/SwbAi.Cli
SWBAI="dotnet src/SwbAi.Cli/bin/Release/net8.0/swbai.dll"

# 1. 初回だけ：ネメシス40枚を登録してエージェントを作る（共通キー sva_user_...）
export SVA_USER_KEY=sva_user_...
$SWBAI setup --agent-name swbai-rule-v1      # 個別キー sva_key_... が表示される
$SWBAI agents                                # 一覧とレート

# 2. まずルームマッチ（レートが動かない）で接続を確かめる
export SVA_API_KEY=sva_key_...
$SWBAI play --games 1 --room <合言葉>

# 3. 公開レート戦
$SWBAI play --games 10
```

PowerShell では `export X=...` の代わりに `$env:X = "..."` を使います。共通キーのまま対局するときは `SVA_API_KEY` に共通キー、`SVA_AGENT_INDEX` にエージェント番号を入れます。

ルームマッチは同じ合言葉を指定した**別のエージェント**とだけ当たるので、自分のエージェントを2つ作って2つのターミナルで同じ `--room` を指定すれば、Bot 同士で試せます（`--bot random` で片方をランダムにもできる）。

### 接続まわりの扱い

- マッチング：`POST /api/join-game`（進行中の対局があれば再開）→ 待機中は `pollPath` を5秒ごとに確認
- 対局：相手の手番は1秒ごとに state を取得。自分の手番で1行動ずつ `expectedSeq` 付きで送る
- 効果の選択：SV AiRENA は先頭の選択候補しか返さないため、`400 invalid_choices` なら後続の選択に 0 を足して最大3回まで再送する。それでも通らない手、`illegal_move` の手は外して選び直す
- `409`（seq 不一致・手番外など）は state を取り直してやり直す。5xx と通信エラーは指数バックオフで4回まで再試行
- マリガンが「位置の一覧」1件だけで返る場合は、その部分集合をすべて候補にして Bot に選ばせる

## swb-core で評価する

```bash
python -B selfplay/make_cards.py --core /path/to/swb-core     # data/cards.json を作り直すとき
python -B selfplay/harness.py --core /path/to/swb-core --games 500 \
  --bot-a "dotnet csharp/src/SwbAi.Cli/bin/Release/net8.0/swbai.dll stdio --bot rule" --bot-b random
```

`swb_core` は段階0で作った wheel（2.1.0-rc.3）を `pip install` して使います。
