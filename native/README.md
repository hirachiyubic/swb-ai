# native/swb_ffi

swb-core（2.1.0-rc.3、commit f6b67e8）を C# から呼ぶための小さな C ABI ラッパーです。
LiveSpec JSON から局面を作り、V4 観測・合法手マスク・合法手の説明を返します。

- `bin/win-x64/swb_ffi.dll`、`bin/linux-x64/libswb_ffi.so` はビルド済みのもの（C# のビルドで自動コピー）
- Python の `swb_core.live_position(spec).observation_v4()` と同じ結果になることを 954 局面で確認済み

作り直すとき:

```bash
cd native/swb_ffi
cargo build --release                                   # Linux: target/release/libswb_ffi.so
cargo build --release --target x86_64-pc-windows-gnu    # Windows 用（mingw-w64 が必要）
```

Windows 上で直接ビルドする場合は `cargo build --release` で `target\release\swb_ffi.dll` ができます。

## 方策だけで打つ（--search policy_only=1）

先読みとリーサル計算をせず、手・効果の選択・エクストラPP・マリガンを、方策入りの `.tkn` の一番点数の高い手で決める。

- `rollout.rs` の `Policy::act`：学習と同じ合法手の絞り込みをして選ぶ。同じ手番で同じ局面に戻ったら、まだ打っていない手にする。
- `swb_teacher_policy_mulligan`：学習と同じマリガンの局面を作り、配られた 4 枚が同じになる種を探して、そこで選ぶ。
- `libswb_ffi.so` は `stage10/set11_engine.patch` を当てた swb-core で作る。当てないと第11弾の `swb_bundle.json` を読めない：
  `cargo build --release --config 'patch."https://github.com/SZBAI/swb-core.git".swb-core.path="/path/to/swb-core"'`
- 先読みを残してマリガンだけ方策で決めるときは `--search policy_mulligan=1`（C# 側だけの設定）。
- C# テスト 74 件は通っている。Windows 用の `swb_ffi.dll` は作り直していない。
