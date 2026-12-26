"""Transformer の価値を、C# の Bot に代わって PyTorch（bf16）で計算する小さなサーバー。

    python -B value_server.py policy.pt /tmp/token.sock [スレッド数=2]
    swbai play --bot teacher --value-model unix:/tmp/token.sock ...

ONNX Runtime より AMX の bf16 が速いので、探索の採点をこちらに任せる。
やりとり: 局面の数 int32、観測 uint8[n,1792] を受け取り、価値 float32[n] を返す。つながりは 1 本ずつ順に受ける。
tokennet.py（段階16）を import できる場所で動かす。
"""
import os
import socket
import struct
import sys

import numpy as np
import torch

OBS = 1792


def recv(conn, n):
    buf = bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        k = conn.recv_into(view[got:])
        if k == 0:
            return None
        got += k
    return buf


class Value:
    def __init__(self, path, threads):
        from tokennet import load

        torch.set_num_threads(threads)
        self.net = load(torch.load(path, map_location="cpu", weights_only=False)).eval()

    def __call__(self, obs):
        x = torch.from_numpy(obs)
        with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16):
            v = self.net(x, torch.zeros(len(x), 112, dtype=torch.bool), 64)[1].float().numpy()
        if not np.isfinite(v).all():
            raise ValueError("価値に数でない値があります")
        return v


def main():
    path, sock_path = sys.argv[1], sys.argv[2]
    value = Value(path, int(sys.argv[3]) if len(sys.argv) > 3 else 2)
    value(np.zeros((8, OBS), np.uint8))
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.bind(sock_path)
    s.listen(4)
    print("待ち受け中:", sock_path, flush=True)
    while True:
        conn, _ = s.accept()
        with conn:
            try:
                while (head := recv(conn, 4)) is not None:
                    n = struct.unpack("<i", head)[0]
                    body = recv(conn, n * OBS)
                    if body is None:
                        break
                    conn.sendall(value(np.frombuffer(body, np.uint8).reshape(n, OBS)).astype("<f4").tobytes())
            except (OSError, ValueError) as e:
                print("つながりを閉じます:", repr(e), flush=True)


if __name__ == "__main__":
    main()
