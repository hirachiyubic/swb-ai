# scale.py 入力 出力 倍率 ：勝率の出力の傾きだけを変える（探索の中でのONNXの効き具合が変わる）
import onnx,sys
from onnx import numpy_helper as h
m=onnx.load(sys.argv[1])
for i in m.graph.initializer:
    if i.name.startswith('value.'): i.CopyFrom(h.from_array(h.to_array(i)*type(h.to_array(i).flat[0])(float(sys.argv[3])),i.name))
onnx.save(m,sys.argv[2])
