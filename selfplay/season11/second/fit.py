# 最後の層だけを、後攻×クラスのときに効く補正として合わせる（局ごとの5分割で確かめる）： fit.py nm|royal 出力.onnx
import pickle,sys,numpy as np,torch,onnx
from onnx import numpy_helper as H
torch.set_num_threads(int(__import__("os").environ.get("TH","2")))
BASE='/home/user/models/ens2.onnx'
W={i.name:torch.tensor(H.to_array(i).copy()) for i in onnx.load(BASE).graph.initializer}; DIV=float(H.to_array(onnx.load(BASE).graph.node[0].attribute[0].t))
def feats(X):
    o=[]
    for i in range(0,len(X),2048):
        x=torch.tensor(X[i:i+2048]).float()/DIV; q=[]
        for m in ('m0_','m1_'):
            h=torch.relu(x@W[m+'body.0.weight'].T+W[m+'body.0.bias']); h=torch.relu(h@W[m+'body.2.weight'].T+W[m+'body.2.bias']); q.append(h)
        o.append(torch.stack(q,1))
    return torch.cat(o)  # n,2,1024
V=torch.stack([W[m+'value.weight'][0] for m in ('m0_','m1_')]); VB=torch.stack([W[m+'value.bias'][0] for m in ('m0_','m1_')])
KD=160
def basis(h):  # h: N,2,1024 → モデルごとの主成分（補正はこの向きだけに足す）
    o=[]
    for k in (0,1):
        q=h[:,k]; c=q.T@q/len(q)-torch.outer(q.mean(0),q.mean(0)); e,u=torch.linalg.eigh(c); u=u[:,-KD:]; o.append(u/ (e[-KD:].clamp(min=1e-6)).sqrt())
    return torch.stack(o)  # 2,1024,KD
def proj(h,U): sh=h.shape; q=h.reshape(-1,2,1024); return torch.stack([q[:,k]@U[k] for k in (0,1)],1).reshape(*sh[:-1],KD)
def val2(z0,p,d,b): return torch.tanh(z0+(p*d).sum(-1)+b).mean(-1)
def fit(z0,p,win,w,df,l2,tau=8.,out=1.0,it=200,wb=3.):
    c=p.reshape(-1,2,KD).mean(0); d=torch.zeros(2,KD,requires_grad=True); b=torch.zeros(2,requires_grad=True); o=torch.optim.Adam([d,b],lr=.02); y=1-win; pc=p-c
    same=(p[:,1:]-p[:,:1]).abs().amax((2,3))<1e-6; pw=torch.tensor([wb]+[.5]*(p.shape[1]-2))*(~same)
    for k in range(it):
        s=-val2(z0,pc,d,b)*tau; rk=(torch.nn.functional.softplus(-(s[:,:1]-s[:,1:]))*pw).sum(1)/3
        z=(z0[:,0]+(pc[:,0]*d).sum(-1)+b).mean(-1); l=(w*(rk+out*torch.nn.functional.binary_cross_entropy_with_logits(2*z,y,reduction='none'))).mean()+l2*(d**2).sum()
        o.zero_grad(); l.backward(); o.step()
    return d.detach(),(b-(c*d).sum(-1)).detach()
def rep(v,win,m):
    s=-v; a=s[:,0]-s[:,1]; z=torch.atanh(v[:,0].clamp(-.999,.999)); y=1-win; q=(a[m]>0).float()
    return '上位>Bot %.3f(勝ち局%.3f 差%+.4f) 上位>軽い %.3f 損失%.4f'%(q.mean(),q[win[m]>0].mean(),a[m].mean(),(s[:,:1]>s[:,2:]).float().mean(),torch.nn.functional.binary_cross_entropy_with_logits(2*z,y))
def load(n):
    A=pickle.load(open(n+'.pkl','rb')); X=np.stack([r['x'] for r in A]); h=feats(X.reshape(-1,1792)); U=basis(h); p=proj(h,U).reshape(len(A),7,2,KD); z0=((h*V).sum(-1)+VB).reshape(len(A),7,2)
    win=torch.tensor([float(r['win']) for r in A]); g=np.unique([r['g'] for r in A],return_inverse=True)[1]
    return A,X,z0,p,U,win,torch.where(win>0,1.,.6),g,torch.tensor((X[:,0]!=X[:,1]).any(1))
def cv(D,**k):
    A,X,z0,p,U,win,w,g,df=D; fold=np.random.RandomState(0).randint(0,5,g.max()+1)[g]; v=torch.zeros(len(A),7)
    for f in range(5):
        t,e=torch.tensor(fold!=f),torch.tensor(fold==f); d,b=fit(z0[t],p[t],win[t],w[t],df[t],**k); v[e]=val2(z0[e],p[e],d,b)
    return v
if __name__=='__main__':
    D=load(sys.argv[1]); A,X,z0,p,U,win,w,g,df=D; print(len(A),'元',rep(val2(z0,p,torch.zeros(2,KD),torch.zeros(2)),win,df),flush=True)
    for l2 in (.3,.1,.03,.01,.003): print(l2,rep(cv(D,l2=l2),win,df),flush=True)
