# 価値の微調整：勝敗への当てはめ＋元の重みからの離れすぎを罰する。局ごとに分けた交差検証で効果を見る
import numpy as np,torch,sys,time,copy
from diag import *
BASE='/home/user/models/ppo_focus_u88114.onnx'
def fit(X,y,w,mode,lr,ep,wd,base=BASE,seed=0,ls=0.0):
    torch.manual_seed(seed); n=Net(base); n0=[p.detach().clone() for p in n.parameters()]
    ps={'head':list(n.v.parameters()),'top':list(n.v.parameters())+list(n.b.parameters()),'all':list(n.parameters())}[mode]
    ids=[i for i,p in enumerate(n.parameters()) if any(p is q for q in ps)]; allp=list(n.parameters())
    o=torch.optim.Adam(ps,lr=lr); N=len(X); B=256; steps=ep*((N+B-1)//B); k=0
    XT=torch.tensor(X); yt=torch.tensor((y+1)/2).float()*(1-2*ls)+ls; wt=torch.tensor(w).float()
    for e in range(ep):
        pm=torch.randperm(N)
        for i in range(0,N,B):
            j=pm[i:i+B]; z=n(XT[j].float())*2   # (tanh(z)+1)/2 = sigmoid(2z)
            l=(torch.nn.functional.binary_cross_entropy_with_logits(z,yt[j],reduction='none')*wt[j]).mean()
            if wd: l=l+wd*sum(((allp[q]-n0[q])**2).sum() for q in ids)
            for q in o.param_groups: q['lr']=lr*(1-k/steps)
            o.zero_grad(); l.backward(); o.step(); k+=1
    return n
def auc(s,t):
    r=np.argsort(np.argsort(s)); a=t.sum(); return (r[t>0].sum()-a*(a-1)/2)/(a*(len(t)-a)) if 0<a<len(t) else np.nan
def met(z,y,cl,M):
    t=(y+1)/2; p=1/(1+np.exp(-2*z)); p=np.clip(p,1e-5,1-1e-5)
    ll=-(t*np.log(p)+(1-t)*np.log(1-p)).mean()
    # 対面×手番側×ターン帯をそろえた中での見分け（指し手の良し悪しに効く部分）
    A=[];W=[]; T=np.minimum(M[:,3]//5,3)
    for c in '1234567':
        for s in (0,1):
            for b in range(4):
                k=(cl==c)&(M[:,2]==s)&(T==b)
                if k.sum()>30 and 0<t[k].sum()<k.sum(): A.append(auc(z[k],t[k]));W.append(k.sum())
    return ll,((z>0)==(y>0)).mean(),np.average(A,weights=W)
if __name__=='__main__':
    X,M,g,cl,info=load(); y=M[:,1]; G=g.max()+1
    w=1/np.bincount(g)[g]; w=w/w.mean()
    rng=np.random.RandomState(1); fold=rng.randint(0,5,G)[g]
    print('元のまま',['%.4f'%v for v in met(pred(Net(BASE),X),y,cl,M)],flush=True)
    print('全クラス版',['%.4f'%v for v in met(pred(Net('/home/user/models/fc_allclass_v1.onnx'),X),y,cl,M)],flush=True)
    for a in sys.argv[1:]:
        mode,lr,ep,wd=a.split(','); t=time.time(); Z=np.zeros(len(y))
        for f in range(5):
            k=fold!=f; n=fit(X[k],y[k],w[k],mode,float(lr),int(ep),float(wd)); Z[~k]=pred(n,X[~k])
        print(a,['%.4f'%v for v in met(Z,y,cl,M)],'%.0fs'%(time.time()-t),flush=True)
