# 段階9：練習相手を実戦並みに強くしてから、BOT2 を鍛える

Colab では **`stage9_partner_colab.ipynb` を L4 で「すべてのセルを実行」**するだけ（約 6 時間）。`python -B stage9/make_notebook.py` で作り直す。
始める前に `bot2_m3_m2_ladderfix2.onnx` と `ppo_fc_allclass_v1.onnx` を Drive の `swb/models/` に置く。

## なぜ

後攻のネメシス戦31局は実戦 29% なのに、同じ局面からの打ち直しは 77%。上位の手を覚えさせただけの相手役でも 81% で変わらない（`selfplay/lossan/README.md`）。
BOT2 は弱い相手とばかり練習していると見て、先に BOT2 に勝つ相手役を作る。

## 中身

1. **相手役**：全クラス用の `ppo_fc_allclass_v1` から始め、7 クラスの上位デッキを持って、固定した BOT2 に勝つように学ぶ。
   上位（1800 以上）の約 30 万手を覚えさせた重み（`selfplay/partner`、top_b）は、探索なしで BOT2 に 6% しか勝てず（allclass は 31%、1,000 局ずつ）、出発点から外した。`--ref` で top_b に引き戻すのも、手元の 6 分の試しで 32%→24% と弱くなったので使わない（引き戻さないと 29%）。
   学習率は 5e-5。手元（512 並列・minibatch 2,048・8 分）では 1e-4 で勝率が 31%→25% 前後に下がり、3e-5 では 31% を保った。伸びるところまでは手元では見ていない。
2. **関門**：いまの BOT2 の勝率が、相手役を替えて下がったかを探索つきで測る。下がらなければ 3 を飛ばす。168 局ずつなので差の誤差は ±5% ほどあり、明らかな失敗だけを落とすもの。
3. **BOT2**：6 割を固定した相手役、残りを自分自身と。7 割は後攻。相手の手番の局面も価値の学習に使う（`--opp-value`）。
4. **評価**：新旧の BOT2 × 新旧の相手役。探索 2/8、α0.5。

`stage3/train_ppo.py` に足したもの：`--fixed-opp` `--second-frac` `--opp-value` `--ref` `--ref-coef` `--my-boost` `--my-deck-file`。

## 残るもの（Drive の `swb/`）

- `ppo/partner_v1/`・`ppo/bot2_partner_v1/`：`last.pt`（続きから）、`policy_latest.pt`（別の学習の `--init` に）、`ppo_policy.onnx`
- `results/stage9_partner_v1_<日時>.onnx`・`results/stage9_bot2_partner_v1_<日時>.onnx`
- `results/stage9_<日時>.json`：4 つの組み合わせの勝率。先攻（first）・後攻（second）、クラス別（by_class）、クラス×先後の勝ち数と局数（by_class_turn。seat0/seat1 は席の番号で、先後ではない。1 マス 12 局ほどなので目安）

## 分かっていないこと

相手役が BOT2 の癖だけを突く打ち方になる恐れはある。本当に強くなったかはランクマでしか分からない。

## 気をつけること

`席 0 = 先攻` ではない。先攻は swb-core が種から決める。`train_ppo.py --second-frac` は、望む先後になる種を選んで合わせている（最初は席だけを偏らせていて、先後は半々のままだった）。
