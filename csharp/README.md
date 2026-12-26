# C# 側（段階1：ルールベース Bot と SV AiRENA 接続）

.NET 8。`dotnet test` で単体テスト（30件）が通ることを確認済み。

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
7. 効果の対象：相手フォロワーなら脅威度が最大のもの、手札なら最も軽いもの。SV AiRENA は候補を番号でしか返さないので、`data/choice_hints.json`（`selfplay/make_choice_hints.py` で swb-core から作る「カードと行動ごとの選択対象の種類」）を見て候補を盤面・手札から組み立てる。表にないカード（誠心なる尽小花など対象が混在するもの）や候補数が合わないときは先頭を選ぶ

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

ルームマッチは同じ合言葉を指定した**別のエージェント**とだけ当たります。自分のエージェント2体の対戦は `selfplay` で1コマンドにまとめられます（共通キーだけで動き、個別キーは不要）。

```powershell
$env:SVA_USER_KEY = "sva_user_..."
dotnet src\SwbAi.Cli\bin\Release\net8.0\swbai.dll selfplay --games 10              # #1 と #2 を10局
dotnet src\SwbAi.Cli\bin\Release\net8.0\swbai.dll selfplay --games 10 --bot-b random
```

`--agents 1,2` で使うエージェント番号、`--room` で合言葉（省略時はランダム）、`--log-dir` で保存先（既定 `results`）を変えられます。1手ごとのログは `results/selfplay-日時.log`、1局ごとの結果は同名の `.jsonl` に残ります。2026-12-17 に自分のエージェント2体のルームマッチで1局完走（全69手、拒否0回）を確認済み。

### 接続まわりの扱い

- マッチング：`POST /api/join-game`（進行中の対局があれば再開）→ 待機中は `pollPath` を5秒ごとに確認（ルームマッチでは `pollPath` なしの待機応答が来るので、そのときは join-game を送り直す）
- 対局：相手の手番は1秒ごとに state を取得。自分の手番で1行動ずつ `expectedSeq` 付きで送る
- 効果の選択：先頭の選択は上の選択ヒントで中身を推定して選ぶ。後続の選択は返ってこないため、`400 invalid_choices` なら後続の選択に 0 を足して最大3回まで再送する。それでも通らない手、`illegal_move` の手は外して選び直す
- `409`（seq 不一致・手番外など）は state を取り直してやり直す。5xx と通信エラーは指数バックオフで4回まで再試行
- マリガンが「位置の一覧」1件だけで返る場合は、その部分集合をすべて候補にして Bot に選ばせる

## 探索 Bot で動かす（おすすめ）

swb-core 付属の探索 Bot（BC の教師）を、AiRENA の盤面から組み立てた局面で動かします。効果の対象選びも探索で決め、相手の伏せ札は相手の登録デッキ（initialDeck）から推定します。

```powershell
dotnet src\SwbAi.Cli\bin\Release\net8.0\swbai.dll play --games 1 --room <合言葉> --bot teacher
# 強さと速さは --worlds（既定 2）と --beam（既定 8）で調整。ランクマには --worlds 6 --beam 24 がおすすめ
```

シミュレータ（`selfplay/arena_sim.py`、相手は21デッキの RuleBot）で 210局 **89.0%**（先攻 93勝・後攻 94勝）。クラス別はエルフ 93%、ロイヤル 87%、ウィッチ 83%、ドラゴン 87%、ナイトメア 90%、ビショップ 90%、ネメシス 93%。1手の思考は中央値 43ms、最大 2秒。
`--worlds 6 --beam 24` では 210局 **92.9%**（先攻 97勝・後攻 98勝、エルフ 100%、ロイヤル・ドラゴン 87%）、1手の中央値 0.16秒、最大 6秒。
同じ探索に相手の手札まで見せた場合（swb-core 上で直接）は 2/8 で 91.4% なので、AiRENA の盤面からの組み立てによる損はほぼありません。

### デッキの選び方（setup --deck）

`setup --deck nightmare`（または `royal`）で、AiRENA 上位の Nightmare-Champ / Royal-Champ と同じ40枚を登録してエージェントを作れます（既定は `nightmare`、元のネメシスは `--deck nemesis`）。`--deck bishop` は上位ビショップ「きんちゃく」（レート 2001）と同じ「地害の兎」型の40枚です。

```powershell
dotnet src\SwbAi.Cli\bin\Release\net8.0\swbai.dll setup --deck nightmare --agent-name swbai-teacher-nm
```

探索 Bot 同士（2/8）で、こちらのデッキだけを替えて21デッキの探索 Bot と 210局ずつ戦わせた結果は、ネメシス 41%（2シード 420局）、ナイトメア **69.0%**、ロイヤル **68.1%** でした。
ネメシス（Nemesis-Champ と同じ40枚）は融合など手順の複雑なカードが多く、探索 Bot が使いこなせていないとみられます。
C# 経由（`arena_sim.py --deck-a`）でルールBotと戦わせると、ナイトメア 168局で 166勝（98.8%）、ロイヤル 84局で全勝でした。

### 評価の重み（--weights）

`--weights hand_power=0.15,hand_card=1.3` のように、探索の評価関数の重みを変えられます（名前は swb-core の `Weights`。`none` で swb-core の既定値）。
手札を重く見る設定は探索 Bot 同士で基準比 +4pt 前後でしたが、ぶれと見分けきれていないので、既定ではまだ変えていません。

### 盤面評価をモデルの勝ち負け予測にする（--value-model）

`--value-model ppo_policy.onnx` で、探索の葉（ターンを終えた局面）の評価を、モデルの価値出力（手番側から見た -1〜1）に差し替えます。
`--value-alpha 0.5` なら、モデルと手書き評価を半々で混ぜます（既定 1 でモデルだけ）。ターン内の手順の絞り込みは手書き評価のままです。
モデルは段階2の bc_policy.onnx でも段階3の ppo_policy.onnx でも、入力 obs[n,1792]・出力 value[n] の形なら使えます。2/8 で1手の中央値は 0.07秒程度です。

`--value-model unix:/tmp/token.sock` なら、価値の計算を `stage16/value_server.py`（Transformer を PyTorch の bf16 で動かす）に頼みます。AMX のある CPU では、ONNX より速く計算できます（2 スレッドで毎秒約 1,400 局面）。

### 深い探索のメモリ（局面を小さく持つ探索）

swb-core の探索は、読み終わった局面（葉）を複製のまま全部抱えます（1つ 50〜90KB、16/64 で1手に 4 万個超）。
`native/swb_ffi/src/compact.rs` は同じ探索を、局面の持ち方だけ変えて行います（既定で有効）。

- 葉は「世界の出発点からの手順と評価値」だけで持ち、複製は評価に渡したらすぐ捨てる（評価待ちは 256 個まで）
- ビームの各段でも、子の局面は採点したら捨て、残すと決まった子だけ作り直す
- 世界は 1 つずつ探索する（メモリは世界数に比例しない）
- 相手の応手を読む葉だけ、手順をたどって局面を作り直す

選ぶ手は元の探索と同じです（手書き評価で 2/8・4/16・16/64 の計 746 手がすべて一致。`python -B selfplay/search_duel.py equiv --a 16/64`）。
同じ 1 局（87 手、価値モデルつき、Python から呼んだプロセス全体のピーク。うち約 110MB はモデルと Python）:

| 設定 | 元の探索 | 世界を4つずつ | 局面を小さく持つ |
| --- | --- | --- | --- |
| 16/64 | 1,376MB・1手平均 2.1秒 | 604MB・2.0秒 | **164MB・1.6秒** |
| 32/128 | 16GB 超で落ちる | 623MB・4.1秒 | **160MB・3.3秒**（最大 14秒） |
| 64/256（序盤 40 手） | － | － | **161MB・3.2秒**（最大 22秒） |

`--search compact=0` で元の探索に戻せます（そのときは `--world-chunk` で世界を分ける数を変えられます）。
`--search` には `node_cap`（1 世界で展開する手の上限、既定 20000）、`reply_beam`（相手の応手のビーム幅、既定 6）、`reply_cap`（1 世界で応手を読む葉の数、既定 14）なども渡せます。

### 相手の応手の先まで読む（--search extra_plies=2）

元の探索は「自分の手番 → 相手の応手」までを読みます。`--search extra_plies=2` で、相手の応手の評価値上位 2 つ（`deep_top`）について
「自分の次の手番 → その次の相手の手番」まで読みます。メモリは変わらず（16/64 で約 160MB）、1手の時間は約 3 倍（平均 2.0秒 → 6.5秒、最大 19秒）。
AiRENA の制限時間は 1 行動 5 分です。

探索つきの直接対決（2026-12-21、ppo_fcplus_u77352・α0.5、相手デッキ 21 種 × 4 局 = 84 局、`selfplay/search_duel.py duel`）:

| A 対 B | A の成績 | A の勝率 |
| --- | --- | --- |
| 32/128 対 16/64 | 47勝37敗 | 56.0%（±5.4） |
| 16/64＋extra_plies=2 対 16/64 | 38勝46敗 | 45.2%（±5.4） |

先まで読む設定は強くなっていません（既定は extra_plies=0 のまま）。32/128 はやや良さそうですが、84 局では誤差の範囲です。

### リーサル計算と、顔を詰める加点（--search lethal_nodes=..., face=..., setup=...）

`--search lethal_nodes=1000000,lethal_worlds=8` で、探索の前に「このターンで倒し切れる手順」を大きい予算で探します（`native/swb_ffi/src/lethal.rs`）。
伏せ札を 8 通りに推定し、全部で勝てる手順だけを打ちます。

`--search face=0.2,setup=0.15` は評価値への加点です（`native/swb_ffi/src/aggro.rs`、既定はどちらも 0 で無効）。

- `face`: 相手リーダーの減った体力の割合 × face
- `setup`: 次の自分の手番に届く打点（盤面の攻撃力、守護がいれば最大の 1 体ぶんを引く、進化 +2 / 超進化 +3、手札の疾走を次の PP の範囲で）÷ 相手の体力、の 2 乗 × setup

手元の直接対決（2026-12-21、ppo_fcplus_focus_u88114・α0.5・8/32・リーサル計算つき同士、84 局）では強くなっていません。

| A（B は加点なし） | A の成績 | A の勝率 |
| --- | --- | --- |
| face=0.2, setup=0.15 | 41勝43敗 | 48.8% |
| face=0.5, setup=0.3 | 36勝48敗 | 42.9% |
| setup=0.15 だけ（69 局で打ち切り） | 35勝34敗 | 50.7% |
| face=0.1 だけ（66 局で打ち切り） | 29勝37敗 | 43.9% |
| hand_card=0.3（42 局で打ち切り） | 19勝23敗 | 45.2% |
| alpha=0.3（31 局で打ち切り） | 15勝16敗 | 48.4% |

### 相手のリーサル読みと、次のターンのリーサル読み（--search opp_lethal=..., next_lethal=...）

相手の応手を読むときに、倒し切りを専用の探索（`find_lethal`）で確かめます（`native/swb_ffi/src/compact.rs` の `RaceCfg`、既定はどれも無効）。

- `opp_lethal=500`: 相手が返しでこちらを倒し切れるかを、世界ごとに 500 手まで探す。倒し切れる世界では負けとして数える
- `next_lethal=500`: 相手が倒し切れない世界で、相手の一番良い応手のあと、次の自分の手番で倒し切れるかを探す。倒し切れるなら評価値を `next_weight`（既定 0.5）だけ勝ちに近づける
- `next_top=3`: 1 つの葉につき、次の手番を探す回数の上限

相手がリーサルを持つ局面 360 個のうち 125 個を、元の応手のビーム（幅 6）は見落としていました。それでも勝率は上がらず、使っていません。
結果は `selfplay/value_tune/README.md` の「相手のリーサル読み」。Windows の `swb_ffi.dll` は作り直していないので、Linux だけで使えます。

### デッキ専用のマリガンと、進化を残す加点（--mulligan nightmare, --search ep_hold=...）

`--mulligan nightmare` は、レート1900以上のほぼ同じ40枚の7体が公開対局で残した札をまとめた表でマリガンします（省略するとコスト3以下を残す）。
相手のデッキは対局の初めから公開されているので、相手クラスごとの表（`Decks.NightmareMulliganByClass`）を引きます。たとえばエルフ相手ではグレモリーと徒姫を戻し、ネメシス相手ではイステンデッドを残します。

`--search ep_hold=0.08` は、残っている進化ポイント1つごとの加点です（`sep_hold` は超進化、どちらも既定は 0 で無効）。
上位の公開対局との手番内の一致率は 71.0% から 75.0% に上がりました（617局面）。ただし手元の対戦では勝率が上がらず（2/8、手書き評価、なし 91/133、0.05 で 86/133、0.1 で 86/134）、使っていません。

### クレスト（紋章）と相手の公開手札

2026-12-22 までは、AiRENA のクレストを swb-core に渡しておらず、ランクマの探索と盤面評価は紋章がないものとして動いていました。
公開対局 500 件のうち 427 件で紋章が出ていて、イステンデッド（毎ターン、破壊時能力を持つ味方と敵フォロワーを1体ずつ破壊）も含まれます。
今は `data/crests.json`（表示名 → swb-core の紋章・信仰、`stage8/crest.py` で生成）で対応づけて渡します。公開対局 2,222 件に出た紋章はすべて表にあります。
新しいカードの紋章が増えたら作り直してください（表にない紋章は省いて続けます）。相手の手札のうち公開された札（`publicHand`）も渡します。

### 上位の手をまねた方策を足す（--prior-model, --prior-weight）

`--prior-model arena_bc.onnx --prior-weight 0.02` で、手ごとの平均評価値に「重み × 方策の対数確率」を足して手を選びます（効果の選択には使わず、倒し切れる手順があるときも変えません）。
学習に使っていない上位の局面（441 局面）での手番内一致率は 70.3% から 78〜79% に上がりましたが、手元の対戦（2/8、80 局ずつ）では、なし 59 勝、0.02 で 51 勝、0.05 で 45 勝と下がったので、既定では使いません。

### 相手視点の局面だけ別のモデルで採点する（--opp-value-model）

探索の葉には「相手が次に手を選ぶ局面」（自分の手番を終えた直後）と「自分が次に手を選ぶ局面」（相手の応手の後）があり、
価値モデルには次に手を選ぶ側の視点の観測を渡しています。`--value-model` に自分のデッキに特化したモデル、
`--opp-value-model` に全クラスを学習したモデルを渡すと、前者は自分視点、後者は相手視点の局面だけを採点します。

    swbai play --bot teacher --worlds 16 --beam 64 --value-model focus.onnx --opp-value-model allclass.onnx --value-alpha 0.5 --search lethal_nodes=1000000,lethal_worlds=8

価値モデルへは同じ観測を二度問い合わせません（観測のハッシュで覚える。効くのは 4% ほど）。
`swbai bench-memory --specs specs.jsonl --value-model M` で、LiveSpec の列に対するメモリの増え方を確かめられます。

## BC 方策で動かす（段階2のモデル）

段階2で学習した `bc_policy.onnx` を、ONNX のまま C# から読んで手を選びます（ONNX Runtime）。

```powershell
cd csharp
dotnet build -c Release src\SwbAi.Cli
$env:SVA_API_KEY = "sva_key_..."
dotnet src\SwbAi.Cli\bin\Release\net8.0\swbai.dll play --games 1 --room <合言葉> --bot policy --model C:\path\to\bc_policy.onnx
# selfplay でも --bot-a policy --model ... が使える
```

仕組み:
1. AiRENA の state を swb-core の公開局面 JSON（LiveSpec）に組み立てる（`SwbAi.Arena/LiveSpecBuilder.cs`）
2. `swb_ffi`（swb-core を C# から呼ぶネイティブライブラリ、`native/swb_ffi`）で局面に戻し、モデルの入力（V4 観測 1792 バイト）と合法手を作る
3. ONNX のロジットが高い順に、AiRENA の合法手と対応が取れる最初の手を送る

マリガンと効果の対象選びは RuleBot が担当します。局面を組み立てられなかった手も RuleBot に任せ、ログに理由が出ます。

必要なファイルはビルド時に出力フォルダへ自動でコピーされます。
- `native/bin/win-x64/swb_ffi.dll`（Windows 用。Linux 用は `native/bin/linux-x64/libswb_ffi.so`）
- `data/swb_bundle.json`（swb-core 2.1.0-rc.3 のルールデータ、MIT）

別の場所の DLL を使うときは環境変数 `SWB_FFI` にフルパスを入れます。

### シミュレータでの確認（2026-12-18）

`selfplay/arena_sim.py` は swb-core の対局を AiRENA 形式の state に直して C# に渡し、実接続と同じ経路を通します。相手は RuleBot（21デッキ）、840局です。

| 構成 | 対 RuleBot 勝率 |
| --- | --- |
| 同じモデルを swb-core 上で直接（参考） | 68.7% |
| 上の構成でマリガンと対象選びを RuleBot に任せた場合 | 63.1% |
| AiRENA 経路（今回の C# Bot） | 53.8% |
| RuleBot を AiRENA 経路で（経路の確認用） | 24.8%（直接 22.4%） |

AiRENA 経路では 840 局すべてで局面を組み立てられ、エラーはありませんでした。勝率が下がるのは、AiRENA が返さない情報（墓場の中身、効果で手札に加わったカードや召喚の履歴、紋章など）を省いているのと、対象選びが RuleBot だからです。

## swb-core で評価する

```bash
python -B selfplay/make_cards.py --core /path/to/swb-core     # data/cards.json を作り直すとき
python -B selfplay/harness.py --core /path/to/swb-core --games 500 \
  --bot-a "dotnet csharp/src/SwbAi.Cli/bin/Release/net8.0/swbai.dll stdio --bot rule" --bot-b random
```

`swb_core` は段階0で作った wheel（2.1.0-rc.3）を `pip install` して使います。
