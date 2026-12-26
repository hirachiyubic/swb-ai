# native/fasttoken

3 層 Transformer（`tokennet.py`、幅 256・8 ヘッド・FF 512）の形勢判断だけを、CPU で速く計算する C のライブラリ。探索から直接呼ぶ。

## 使い方

```bash
python -B export_fast.py policy.pt value.tkn <tokennet.py のあるフォルダ>   # 重みを 1 つのファイルに。数秒
swbai play --bot teacher --worlds 32 --beam 128 --value-model value.tkn --value-alpha 0.5 --search node_cap=80000,threads=4 ...
```

- 同じ作りの新しい重みは、`export_fast.py` で書き出して `.tkn` を差し替えるだけで使える。作りが違えば書き出しか読み込みで止まる。
- `threads=4` は探索を分担するスレッドの数（`native/swb_ffi` の設定）。結果はスレッドの数によらず同じ。1 台で 2 枠を同時に回すなら 2 ずつにする。
- `.tkn` 以外のモデル（ONNX・`unix:`）でも `threads` は使えるが、採点は順番待ちになる。
- 必要な CPU：AVX512-BF16。AMX-BF16 があると約 5 倍速い（なければ AVX-512 で計算する）。どちらもなければ読み込みで止まるので、ONNX を使う。Linux 専用。
- `libfasttoken.so` は `sh build.sh`（gcc 13）、`libswb_ffi.so` は `stage10/set11_engine.patch` を当てた swb-core（f6b67e8）で作る。Windows 用の `swb_ffi.dll` は作り直していないので `threads` は使えない。

## しくみ

1. **計算の使い回し**：カード 1 枚と、カード種類ごとの要約のトークンは、中身が同じなら 1 層目の Q・K・V まで同じ。表に取っておき、2 度目からは写すだけにする（探索の局面では 99% 以上が前に出たトークン）。全体トークンは局面ごとに違うので毎回計算する。
2. **使い回せない部分**：このモデルは全部のトークンが互いを見る。1 枚変わると 2 層目から先は全部変わるので、文章を順に作る LLM の KV キャッシュのようには使い回せない。
3. **行列積**：AMX-BF16 のタイルで計算する。足し込みの本線・正規化・最後の層は fp32。
4. **詰め物なし**：局面ごとの長さのまま計算する。
5. GELU と exp は多項式で近似する（GELU の誤差は 1.2e-4 以下。係数は `fit_gelu.py`）。

`ft_value` は `swb_teacher_set_value_fn` にそのまま渡せる形で、複数のスレッドから同時に呼べる。
