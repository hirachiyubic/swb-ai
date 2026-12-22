# 元・Stage7・重みの平均を、実際のランクマの勝敗と上手い人の1ターンの順位で比べる
from exp4 import *
import onnx
from onnx import numpy_helper as h
def mix(ps,ws,out):
    ms=[onnx.load(p) for p in ps]; D=[{i.name:h.to_array(i) for i in m.graph.initializer} for m in ms]
    for i in ms[0].graph.initializer:
        if D[0][i.name].dtype==np.float32: i.CopyFrom(h.from_array(sum(w*d[i.name] for w,d in zip(ws,D)).astype(np.float32),i.name))
    onnx.save(ms[0],out)
if __name__=='__main__':
    m='/home/user/models/'; S=m+'s7.onnx'; mix([BASE,S],[.5,.5],m+'mix50.onnx')
    X,M,g,cl,_=load(); X2,M2,g2,cl2,_=load('pubdata','pub'); print('自分',g.max()+1,'公開',g2.max()+1)
    q=np.random.RandomState(0).permutation(len(X2))[:20000]; Lv=np.load('/home/user/loop/leaves.npy'); z=np.load('/home/user/loop/rank.npz')['x']; z=z[np.random.RandomState(1).permutation(len(z))[:2500]]
    for f in (BASE,S,m+'mix50.onnx',m+'fc_allclass_v1.onnx',m+'c5.onnx'):
        n=Net(f); print(f[-20:],'自分',['%.4f'%v for v in met(pred(n,X),M[:,1],cl,M)],'公開',['%.4f'%v for v in met(pred(n,X2[q]),M2[q,1],cl2[q],M2[q])],rk(n,z),'葉',leafcorr(n,Lv[:300]),flush=True)
