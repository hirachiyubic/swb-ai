"""libfasttoken.so を Python から使う。f = Fast("value.tkn", threads); v = f(obs uint8[N,1792]) → float32[N]"""
import ctypes as C
from pathlib import Path

import numpy as np

LIB = C.CDLL(str(Path(__file__).resolve().parent / "libfasttoken.so"))
LIB.ft_load.restype, LIB.ft_load.argtypes = C.c_void_p, [C.c_char_p, C.c_int]
LIB.ft_value.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_void_p]
LIB.ft_policy.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_void_p, C.c_void_p]
LIB.ft_free.argtypes = [C.c_void_p]
LIB.ft_stats.argtypes = [C.c_void_p, C.c_void_p]


class Fast:
    def __init__(self, path, threads=1):
        self.p = LIB.ft_load(str(path).encode(), threads)
        if not self.p:
            raise RuntimeError(f"{path} を読めないか、この CPU では使えません（AVX512-BF16 が要る）")

    def __call__(self, obs):
        obs = np.ascontiguousarray(obs, np.uint8)
        assert obs.ndim == 2 and obs.shape[1] == 1792
        out = np.empty(len(obs), np.float32)
        if LIB.ft_value(self.p, obs.ctypes.data, len(obs), out.ctypes.data):
            raise RuntimeError("計算に失敗しました")
        return out

    def policy(self, obs, mask):
        """(形勢 [N], 手の点数 [N,112])。export_fast.py --policy で書き出した重みが要る"""
        obs, mask = np.ascontiguousarray(obs, np.uint8), np.ascontiguousarray(mask, np.uint8)
        assert obs.ndim == 2 and obs.shape[1] == 1792 and mask.shape == (len(obs), 112)
        v, lg = np.empty(len(obs), np.float32), np.empty((len(obs), 112), np.float32)
        if LIB.ft_policy(self.p, obs.ctypes.data, mask.ctypes.data, len(obs), v.ctypes.data, lg.ctypes.data):
            raise RuntimeError("計算に失敗しました（方策の重みが入っていないファイルかもしれません）")
        return v, lg

    def stats(self):
        o = np.zeros(6, np.int64)
        LIB.ft_stats(self.p, o.ctypes.data)
        return dict(zip(("states", "tokens", "new_tokens", "calls", "clears", "ns"), o.tolist()))

    def close(self):
        if self.p:
            LIB.ft_free(self.p)
            self.p = None
