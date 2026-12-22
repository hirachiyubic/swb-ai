import numpy as np,onnx,sys,time,os
from onnx import numpy_helper as H
import jax,jax.numpy as J
Z=np.load('/tmp/lad/vd.npz'); X=Z['X'];Y=Z['Y']; y=Y[:,0].astype(np.float32); g=Y[:,1]; te=(g%5==0); own=Y[:,3]==1; opn=Y[:,4]==1
MD='/mnt/project-files/models/'
def load(p):
    m=onnx.load(p); W={i.name:H.to_array(i) for i in m.graph.initializer}
    return m,{k:J.array(W[k]) for k in('body.0.weight','body.0.bias','body.2.weight','body.2.bias','value.weight','value.bias')}
D=None
for n in onnx.load(MD+'ppo_focus_u88114.onnx').graph.node:
    if n.op_type=='Constant' and D is None: D=float(H.to_array(n.attribute[0].t))
def feat(w,x): h=jax.nn.relu(x@w['body.0.weight'].T+w['body.0.bias']); return jax.nn.relu(h@w['body.2.weight'].T+w['body.2.bias'])
def lg(w,x,k=None,p=0.):
    h=feat(w,x)
    if k is not None: h=h*jax.random.bernoulli(k,1-p,h.shape)/(1-p)
    return 2*(h@w['value.weight'].T+w['value.bias'])[:,0]
def auc(s,t): r=np.argsort(np.argsort(s))+1; n1=t.sum(); n0=len(t)-n1; return (r[t==1].sum()-n1*(n1+1)/2)/(n1*n0)
def ev(L,mask): 
    s=L[mask];t=y[mask]; return 'n%d AUC %.4f logloss %.4f'%(mask.sum(),auc(s,t),np.mean(np.logaddexp(0,s)-t*s))
f=jax.jit(lg)
def pred(w): return np.concatenate([np.asarray(f(w,J.array(X[i:i+4096],J.float32)/D)) for i in range(0,len(X),4096)])
if __name__=='__main__':
    print(D,X.shape,te.sum(),y.mean(),own.mean())
    for n in ('ppo_focus_u88114','ppo_fc_allclass_v1','ppo_fcplus_u77352','bot2_loop3','bot2_loop5','ens3_f88114_allclass_u77352'):
        _,w=load(MD+n+'.onnx') if n[:4]!='ens3' else (0,None)
        if w is None: continue
        L=pred(w); print(n,w['body.0.weight'].shape,'全体',ev(L,te),'| 自分ナイトメア',ev(L,te&own),flush=True)
