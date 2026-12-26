import sys,time; sys.path.insert(0,'/root/work/code')
import numpy as np, torch
from fastnet import *; from card_net import load_card
import fastnet as fn
b=torch.load(HERE/'space.pt',weights_only=False); sp=Space(b['args'],b['features']); G=torch.load('/root/work/g0.pt')
torch.manual_seed(0); v=sp.views(G)
if len(sys.argv)>1:   # 足した部分も 0 でない値にして、計算が合うかを見る
    for i in range(2): v[f'res{i}.b.weight'].normal_(0,.02); v[f'res{i}.b.bias'].normal_(0,.02)
    w=v['body.0.weight']; m=sp.obs_order>=1792; w[:,m]=torch.randn(len(w),int(m.sum()))*.01
z=np.load('/root/work/d1.npz'); X=torch.from_numpy(z['X'][:4096]); R=torch.from_numpy(z['R'][:4096])
old=load_card(torch.load('/root/work/old_full.pt',weights_only=False)['ck']); new=load_card(sp.ckpt(G))
with torch.no_grad(): lo,vo=old(X.float()); ln,vn=new(X.float())
print('元のモデルとの差',float((lo-ln).abs().max()),float((vo-vn).abs().max()))
x,t,r=prep(sp,X,R); pol=Policy(sp,G,True); a,bv,c=pol(x,t,r)
print('AMX推論とPyTorchの差',float((a-ln).abs().mean()),float((bv-vn).abs().max()), 'amx',ax.OK)
L=Leaves(sp,G.clone()); lt,vt,vc,aux=train_forward(sp,L.v,x,t,r,torch.arange(4096)); print('学習側の差',float((lt.detach()-ln).abs().mean()),float((vc.detach()-c).abs().max()))
def grads(ok):
    ax.OK=ok; L=Leaves(sp,G.clone()); lt,vt,vc,aux=train_forward(sp,L.v,x,t,r,torch.arange(4096)); ((torch.log_softmax(lt,1)[:,3]).mean()+vt.square().mean()+vc.square().mean()+aux.square().mean()).backward(); return L.vec.grad
if ax.OK:
    g1,g2=grads(True).clone(),grads(False).clone()
    for k,(at,n,_) in sp.at.items():
        p,q=g1[at:at+n],g2[at:at+n]; c=float((p*q).sum()/(p.norm()*q.norm()+1e-12)); 
        if c<.995: print('勾配のずれ',k,round(c,4),float(p.norm()),float(q.norm()))
    print('勾配の一致 全体',float((g1*g2).sum()/(g1.norm()*g2.norm())))
