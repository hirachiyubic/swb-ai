# 型ごとの使用率と相性（対局ごとに実際に使った札で決めた型）。型の番号は集め直すたびに変わるので、流行の人形ネメシスは「一番多いネメシスの型」で決める
src=open('an2.py').read().split("n=len(ids);O=len(ow)")[0]; exec(src)
from scipy.special import expit
def name(t): return max((r for r,(L,u) in zip(lb.values(),lists) if u==t),key=lambda r:r['rating'])
n=np.zeros(K);[n.__setitem__(t,n[t]+1) for t in np.concatenate([tf,ts])]
DOLL=max((t for t in range(K) if C[t]==6),key=lambda t:n[t])
top=[t for t in np.argsort(-n) if n[t]>=60]
R=np.array([lb[a]['rating'] if a in lb else 0 for a in ids])
W=np.zeros((K,K,2));np.add.at(W,(tf,ts,0),y);np.add.at(W,(tf,ts,1),1);np.add.at(W,(ts,tf,0),1-y);np.add.at(W,(ts,tf,1),1)
hi=np.zeros(K);np.add.at(hi,tf[R[F]>=1600],1);np.add.at(hi,ts[R[Q]>=1600],1)
d3=np.array([G[k]['finishedAt']>='2026-12-27' for k in use]);nw=np.bincount(np.concatenate([tf[d3],ts[d3]]),minlength=K)
print('局',len(G),'型が分かった',len(use),'調べた',len(S),'人形ネメシスの型',DOLL)
# 打ち手の強さと、デッキの強さ・相性を分けた推定
on=len(ow);cut=[on,on+K,on+K+1]
def f(x):
    p,d,h,M=x[:on],x[on:on+K],x[on+K],x[on+K+1:].reshape(K,K)
    z=p[o[F]]-p[o[Q]]+d[tf]-d[ts]+h+M[tf,ts]-M[ts,tf];r=expit(z)-y
    L=np.logaddexp(0,z).sum()-(y*z).sum()+(p**2).sum()/1.2+(d**2).sum()/.5+(M**2).sum()/.24
    gM=M/.12;np.add.at(gM,(tf,ts),r);np.add.at(gM,(ts,tf),-r)
    return L,np.concatenate([np.bincount(o[F],r,on)-np.bincount(o[Q],r,on)+p/.6,np.bincount(tf,r,K)-np.bincount(ts,r,K)+d/.25,[r.sum()],gM.ravel()])
x=minimize(f,np.zeros(on+K+1+K*K),jac=True,method='L-BFGS-B',options=dict(maxiter=500)).x
d=x[on:on+K];M=x[on+K+1:].reshape(K,K);E=expit(d[:,None]-d[None]+M-M.T)
w=hi/hi.sum(); big=[t for t in np.argsort(-hi) if hi[t]>=100]
print('型 クラス 使用率(12/27以降) 1600以上の使用率 | 実際の勝率(局) 打ち手 最多の人の割合 | 腕をそろえた推定: 全体(1600以上の環境) 人形ネメに | 代表')
out={}
for t in sorted(top,key=lambda t:(C[t],-n[t])):
    A=collections.Counter(np.concatenate([o[F[tf==t]],o[Q[ts==t]]]).tolist()); a=W[t].sum(0); r=name(t)
    v=(w*E[t]).sum(); out[int(t)]=dict(cls=int(C[t])+1,share=nw[t]/nw.sum(),share_hi=w[t],raw=a[0]/a[1],n=int(a[1]),est=v,doll=E[t,DOLL],name=r['name'],cards=r['deckCardIds'],rating=r['rating'])
    print(f"{t:2d} {cl[C[t]]} {nw[t]/nw.sum():.1%} {w[t]:.1%} | {a[0]/a[1]:.3f}({a[1]:.0f}) {len(A)}人 {max(A.values())/sum(A.values()):.0%} | {v:.3f} {E[t,DOLL]:.3f} 生 {W[t,DOLL,0]:.0f}/{W[t,DOLL,1]:.0f} | {r['name'][:20]} {r['rating']} | "+' '.join(f'{b}:{E[t,b]:.2f}' for b in big))
json.dump(out,open('meta3.json','w'),ensure_ascii=False)
