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
