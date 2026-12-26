import sys; sys.path.insert(0,'/root/work/code')
import numpy as np, torch
from fastnet import *
b=torch.load(HERE/'space.pt',weights_only=False); sp=Space(b['args'],b['features']); pol=Policy(sp,torch.load('g0.pt')[:sp.n_net])
z=np.load('/mnt/project-files/replays_s11/moves_s11_20261224.npz'); X=torch.from_numpy(z['X'][:,:1792].copy()); un=lambda a:torch.from_numpy(np.unpackbits(a,axis=1)).bool(); M,P=un(z['X'][:,1792:1806]),un(z['X'][:,1806:])
ok=(M.sum(1)>1)&(X[:,3]==1); X,M,P=X[ok],M[ok],P[ok]
L=[pol(*prep(sp,x)[:2])[0] for x in X.split(8192)]; L=torch.cat(L).masked_fill(~M,-1e9); a=L.argmax(1); hit=P[torch.arange(len(a)),a]
f=X[:,5]==1; av=(X[:,30]>>4&1)==1; t=X[:,28]
for n,k in (('先攻',f),('後攻 エクストラPPあり',~f&av),('後攻 エクストラPPなし',~f&~av)): print(n,int(k.sum()),'一致 %.3f'%hit[k].float().mean(), 'モデルが111を選ぶ %.3f'%(a[k]==111).float().mean(),'棋譜が111 %.3f'%P[k,111].float().mean())
L2=L.clone(); L2[:,111]=-1e9; a2=L2.argmax(1); k=~f&av&~P[:,111]; print('111を除いて比べると',float(P[torch.arange(len(a2)),a2][k].float().mean()))
S=torch.from_numpy(np.load('d1.npz')['X']); p=(S[:,30]>>5&1)==1; fl=S[:,657:657+224:2]; co=S[:,656:656+224:2]
u=((fl&32)>0).any(1); print('学習 押したあとの局面',int(p.sum()),'そのうち印のついた手がある',float(u[p].float().mean()),'押す前で印',float(u[(S[:,30]>>4&1)==1].float().mean()))
i=p.nonzero()[:3,0]
for j in i: print('PP',S[j,12:14].tolist(),[(k,int(co[j,k]),int(fl[j,k])) for k in range(112) if co[j,k] or fl[j,k]])
