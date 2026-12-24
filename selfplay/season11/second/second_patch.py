"""価値モデル（average.py の2つ重ね）の .onnx に、後攻のときだけ効く補正を書き足す。

    from second_patch import patch
    patch("ens2.onnx", "out.onnx", {5: (d, b)})

d は [2, 1024]（2つのモデルそれぞれの最後の層の重みに足す分）、b は [2]。クラス番号ごとに渡す。
探索が採点するのは自分のターンを終えた直後の、相手から見た局面。その局面で「見ている側（相手）が先攻」かつ「その相手（自分）のクラスが
一致」のときだけ、最後の層の重みを weight + d にしたのと同じになる。ほかの局面の出力は元のモデルと同じ。
"""
import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as H

FIRST, OPP_CLASS = 5, 7  # 観測（obs_v4）の「見ている側が先攻か」「相手のクラス」の位置
LAST = "/body/body.3/Relu_output_0"


def patch(base, out, fixes):
    m = onnx.load(base)
    g = m.graph
    init = lambda name, v: g.initializer.append(H.from_array(np.asarray(v), name))
    init("sp_at", np.array([FIRST, OPP_CLASS], np.int64))
    init("sp_axis", np.array([1], np.int64))
    new = [h.make_node("Gather", ["obs", "sp_at"], ["sp_key"], axis=1)]
    gates = []
    for c in fixes:
        init(f"sp_want{c}", np.array([[1, c]], np.float32))
        # |key - want| の和が 0 のときだけ 1
        new += [h.make_node("Sub", ["sp_key", f"sp_want{c}"], [f"sp_diff{c}"]),
                h.make_node("Abs", [f"sp_diff{c}"], [f"sp_abs{c}"]),
                h.make_node("ReduceSum", [f"sp_abs{c}", "sp_axis"], [f"sp_far{c}"], keepdims=1),
                h.make_node("Less", [f"sp_far{c}", "sp_half"], [f"sp_is{c}"]),
                h.make_node("Cast", [f"sp_is{c}"], [f"sp_gate{c}"], to=T.FLOAT)]
        gates.append(f"sp_gate{c}")
    init("sp_half", np.float32(0.5))
    nodes = list(g.node)
    for k, p in enumerate(("m0_", "m1_")):
        tanh = next(n for n in nodes if n.op_type == "Tanh" and n.output[0].startswith(p))
        raw, total = tanh.input[0], []
        fix = []
        for c, (d, b) in fixes.items():
            init(f"{p}sp_w{c}", np.asarray(d[k], np.float32)[None])
            init(f"{p}sp_b{c}", np.asarray([b[k]], np.float32))
            fix += [h.make_node("Gemm", [p + LAST, f"{p}sp_w{c}", f"{p}sp_b{c}"], [f"{p}sp_d{c}"], transB=1),
                    h.make_node("Mul", [f"{p}sp_d{c}", f"sp_gate{c}"], [f"{p}sp_g{c}"])]
            total.append(f"{p}sp_g{c}")
        fix.append(h.make_node("Sum", [raw, *total], [f"{p}sp_z"]))
        tanh.input[0] = f"{p}sp_z"
        i = nodes.index(tanh)
        nodes[i:i] = fix
    del g.node[:]
    g.node.extend(new + nodes)
    onnx.checker.check_model(m)
    onnx.save(m, out)


HAND, FLAGS = 22, 30  # 相手（探索している側）の手札の枚数と、64 の位がエクストラPPの残り


def patch_simple(base, out, cls, epp, hand):
    """後攻のとき、終わりの局面の価値に「エクストラPPが残っていれば epp」「手札が5枚より1枚多いごとに hand」を足す。"""
    m = onnx.load(base)
    g = m.graph
    for name, v in {"sq_at": np.array([FIRST, OPP_CLASS], np.int64), "sq_want": np.array([[1, cls]], np.float32), "sq_axis": np.array([1], np.int64),
                    "sq_half": np.float32(0.5), "sq_hand": np.array(HAND, np.int64), "sq_flags": np.array(FLAGS, np.int64), "sq_64": np.float32(64),
                    "sq_2": np.float32(2), "sq_5": np.float32(5), "sq_c1": np.float32(epp), "sq_c2": np.float32(hand),
                    "sq_lo": np.float32(-0.999), "sq_hi": np.float32(0.999)}.items():
        g.initializer.append(H.from_array(np.asarray(v), name))
    last = next(n for n in g.node if "value" in n.output)
    last.output[list(last.output).index("value")] = "sq_value"
    n = h.make_node
    g.node.extend([
        n("Gather", ["obs", "sq_at"], ["sq_key"], axis=1), n("Sub", ["sq_key", "sq_want"], ["sq_diff"]), n("Abs", ["sq_diff"], ["sq_abs"]),
        n("ReduceSum", ["sq_abs", "sq_axis"], ["sq_far"], keepdims=0), n("Less", ["sq_far", "sq_half"], ["sq_is"]),
        n("Cast", ["sq_is"], ["sq_gate"], to=T.FLOAT),
        n("Gather", ["obs", "sq_flags"], ["sq_f"], axis=1), n("Div", ["sq_f", "sq_64"], ["sq_f1"]), n("Floor", ["sq_f1"], ["sq_f2"]),
        n("Mod", ["sq_f2", "sq_2"], ["sq_epp"], fmod=1), n("Mul", ["sq_epp", "sq_c1"], ["sq_t1"]),
        n("Gather", ["obs", "sq_hand"], ["sq_h"], axis=1), n("Sub", ["sq_h", "sq_5"], ["sq_h5"]), n("Mul", ["sq_h5", "sq_c2"], ["sq_t2"]),
        n("Add", ["sq_t1", "sq_t2"], ["sq_t"]), n("Mul", ["sq_t", "sq_gate"], ["sq_tg"]),
        # 出力は相手から見た価値なので引く
        n("Sub", ["sq_value", "sq_tg"], ["sq_new"]), n("Clip", ["sq_new", "sq_lo", "sq_hi"], ["value"])])
    onnx.checker.check_model(m)
    onnx.save(m, out)
