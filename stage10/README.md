# 段階10：第11弾の14デッキとルールBot

swb-core（f6b67e8）は第10弾までしか入っていないので、第11弾の78枚を足し、7クラス×2の14デッキをルールBotで動かす。

- `stage10_set11_colab.ipynb`：Colab。CPU で動く。`make_notebook.py` が下のスクリプトを埋め込んで作る。
- `set11_engine.patch`：swb-core に足りない部品（Rust）とテスト。`git apply` で当てる。
- `set11_cards.py`：第11弾のカードを `bundle.json` の末尾に足す。既存カードの番号は変わらない。
- `rulebot.py`：共通のルールBot。見えている情報だけを使う。
- `plans.py`：14デッキの構成と、デッキごとの方針。
- `round_robin.py` / `watch.py` / `howto.py`：総当たり、1試合の実況、動かし方の説明書。
- `model_check.py`：学習済みモデルが第11弾のデッキを動かせるかを測る。

```
git -C swb-core apply ../swb-ai/stage10/set11_engine.patch
python stage10/set11_cards.py swb-core/data/bundle.json bundle11.json
(cd swb-core && SWB_SET11_BUNDLE=$PWD/../bundle11.json cargo test --test set11 --features search)
(cd swb-core && maturin build --release -o ../wheels) && pip install --no-deps wheels/*.whl
python stage10/round_robin.py --bundle bundle11.json --games 20
```

## 結果（2026-12-23）

- 14デッキの総当たり 3,640 試合で、決着しない試合は 0。先攻の勝率は 54%。
- いちばん勝ったのはスノーマンロイヤル（85%）、いちばん負けたのはドロシースペルウィッチ（18%）。このルールBot同士での数字で、デッキ本来の強さではない。
- `ppo_fc_allclass_v1.onnx`（探索なし）を14デッキのルールBotに当てると、第10弾までの上位デッキでは 73%、第11弾の14デッキでは 37%（各588試合）。

## 決めつけた点

- 《プレジャーコネクター・ラズリ》の10コストの使い方は、4コストの効果（進化）も含むとした。
- 《銀氷の祝祭・フィルレイン》の結晶の起動コストは0とした。
- 番号が公開されていないトークン2種（スノーマンのオニオン軍団、眠れる竜）には、こちらで番号を付けた。
- 使えるカードは、基本カードと第6〜11弾とした。

正式配信の後に、棋譜と照らして確かめる。
