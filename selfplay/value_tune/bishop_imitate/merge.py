# merge.py 出力 モデル1 モデル2：2つの方策のlogitsを平均する1つのONNXにまとめる
import sys,numpy as np,onnx,onnxruntime as ort
from onnx import numpy_helper as H
MD='/home/user/models/'; o,a,b=sys.argv[1:]; A,B=(onnx.load(MD+x+'.onnx') for x in (a,b))
w=lambda m:{i.name:H.to_array(i) for i in m.graph.initializer}; p,q=w(A),w(B)
def f(n):
    x,y=p[n],q[n]
    if n.endswith('.bias'): return np.concatenate([x,y]) if n[:4]=='body' else (x+y)/2
    if n=='body.0.weight': return np.concatenate([x,y])
    if n=='body.2.weight': return np.block([[x,np.zeros_like(x)],[np.zeros_like(y),y]])
    return np.concatenate([x,y],1)/2
for i in A.graph.initializer:
    if i.name.split('.')[0] in('body','policy','value'): i.CopyFrom(H.from_array(f(i.name).astype(np.float32),i.name))
    else: print('そのまま',i.name)
onnx.save(A,MD+o+'.onnx')
s=[ort.InferenceSession(MD+x+'.onnx') for x in(a,b,o)]; I=s[0].get_inputs()[0]; print(I.name,I.shape,I.type)
X=np.load('pd.npz')['X'][:64,:1792].astype(np.uint8 if 'uint8' in I.type else np.float32)
N=[z.name for z in s[0].get_outputs()]; k=N.index('logits'); L=[z.run(None,{I.name:X})[k] for z in s]; print('差',abs(L[2]-(L[0]+L[1])/2).max())
