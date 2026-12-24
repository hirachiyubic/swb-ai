"""価値モデル2つを1つの .onnx にまとめ、出力（logits と value）を平均する。

    python -B selfplay/season11/average.py a.onnx b.onnx 出力.onnx
"""
import sys

import onnx
from onnx import TensorProto, compose, helper


def main():
    models = [onnx.load(p) for p in sys.argv[1:3]]
    nodes, weights = [], []
    for i, m in enumerate(models):
        g = compose.add_prefix_graph(m.graph, f"m{i}_")
        for n in g.node:
            for k, name in enumerate(n.input):
                if name == f"m{i}_obs":
                    n.input[k] = "obs"
        nodes += g.node
        weights += g.initializer
    weights.append(helper.make_tensor("half", TensorProto.FLOAT, [], [0.5]))
    for out in ("logits", "value"):
        nodes += [helper.make_node("Add", [f"m0_{out}", f"m1_{out}"], [out + "_sum"]), helper.make_node("Mul", [out + "_sum", "half"], [out])]
    base = models[0]
    graph = helper.make_graph(nodes, "average", base.graph.input, base.graph.output, weights)
    model = helper.make_model(graph, opset_imports=base.opset_import, ir_version=base.ir_version)
    onnx.checker.check_model(model)
    onnx.save(model, sys.argv[3])


if __name__ == "__main__":
    main()
