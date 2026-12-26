"""マシンの間の受け渡し。共有フォルダに 1 つずつファイルを置く（書くのは持ち主だけ）。

root/config.json              学習の設定（まとめ役が書く）
root/global/g000012.bin       まとめたモデル（fp32）。見出しに通算の局数と、各台のどの差分まで足したか
root/work/w07/d00005.bin      worker 7 の 5 番目の差分（fp16）
root/work/w07/status.json     様子
root/pool/p000012.bin         過去の自分（方策だけ、fp16）
"""
import json
import os
import re
import time
import zlib
from pathlib import Path

import numpy as np
import torch


def write_bin(path: Path, vec: torch.Tensor, half: bool, **meta) -> None:
    raw = (vec.half() if half else vec.float()).numpy().tobytes()
    head = json.dumps({**meta, "half": half, "size": len(raw), "crc": zlib.crc32(raw), "time": time.time()}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(len(head).to_bytes(8, "little") + head + raw)


def read_bin(path: Path):
    """(見出し, ベクトル)。書き途中・未到着・壊れているときは None。"""
    try:
        b = path.read_bytes()
        n = int.from_bytes(b[:8], "little")
        head = json.loads(b[8:8 + n])
        raw = b[8 + n:]
        if len(raw) != head["size"] or zlib.crc32(raw) != head["crc"]:
            return None
        return head, torch.from_numpy(np.frombuffer(raw, np.float16 if head["half"] else np.float32).astype(np.float32))
    except (OSError, ValueError, KeyError):
        return None


def numbered(folder: Path, prefix: str) -> dict[int, Path]:
    try:
        names = os.listdir(folder)
    except OSError:
        return {}
    return {int(m[1]): folder / n for n in names if (m := re.fullmatch(prefix + r"(\d+)\.bin", n))}


def newest(folder: Path, prefix: str, after: int = -1):
    """after より新しい、読める中で一番新しいもの。(番号, 見出し, ベクトル) か None。"""
    files = numbered(folder, prefix)
    for n in sorted(files, reverse=True):
        if n <= after:
            break
        if (r := read_bin(files[n])) is not None:
            return n, *r
    return None


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False))


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default
