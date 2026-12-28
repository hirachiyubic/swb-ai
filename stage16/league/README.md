# 全デッキと練習相手を順番に鍛える

1 段階 = 1 デッキを5,000万場面学習 → 学習の前後を同じ条件で測定（16台で分担）→ 平均で良くなっていれば練習相手を入れ替え → 次のデッキ。10 段階で1周。

- 学習中の相手: 6割が今の自分、2割が過去の自分とv4・v3など、2割がデッキごとの専用モデル（相手のデッキに一番近いものが打つ）
- 専用モデルのデッキを全体の25%混ぜ、前回の勝率が低い相手ほど多く当てる
- 共有フォルダ `/mnt/project-files/cpu_league`: plan.json（順番・周回数）、state.json（様子と結果）、code、models、runs。`stop` を置くと段階の終わりで止まる
- 起動: `league.py --worker N`（1〜16）と `league.py --merge`
- `index.html` は state.json と merge.jsonl を直接読む進捗画面
- ここに無い部品は `/mnt/project-files/cpu_token_classes/code` と同じもの
