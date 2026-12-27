# 対局ごとに実際の型を決めて、同じ打ち手・同じデッキで比べる
import json,collections,numpy as np,bisect,sys
from scipy.optimize import minimize
lb={r['agentId']:r for r in json.load(open('lb.json')) if len(r['deckCardIds'])==40}; G=json.load(open('games.json')); S=json.load(open('seen.json'))
lists=[(collections.Counter(a),t) for a,t in json.load(open('types.json'))]; K=max(t for _,t in lists)+1
cl=['エルフ','ロイヤル','ウィッチ','ドラゴン','ナイトメア','ビショップ','ネメシス']; nm={c['cardId']:c['name'] for r in lb.values() for c in r['deckCards']}
memo={}
def label(k,s):
    if (k,s) not in memo:
        c={int(a):b for a,b in S[k][s].items() if int(a)<90000000}; T=max(1,sum(c.values()))
        memo[k,s]=max((sum(min(v,L[i]) for i,v in c.items())/T,-n) for n,(L,t) in enumerate(lists))
    q=memo[k,s]; return lists[-q[1]][1] if q[0]>=.7 else -1
B=collections.defaultdict(list)
for k,g in G.items(): B[g['firstAgentId']].append((g['finishedAt'],k,0)); B[g['secondAgentId']].append((g['finishedAt'],k,1))
T={}
for a,v in B.items():
    v.sort(); kn=[i for i,(t,k,s) in enumerate(v) if k in S]
    for i,(t,k,s) in enumerate(v):
        j=bisect.bisect_left(kn,i)
        if j<len(kn) and kn[j]==i: T[k,s]=label(k,s); continue
        l=label(v[kn[j-1]][1],v[kn[j-1]][2]) if j>0 else None; r=label(v[kn[j]][1],v[kn[j]][2]) if j<len(kn) else None
        if l is not None and l==r: T[k,s]=l
use=[k for k in G if T.get((k,0),-1)>=0 and T.get((k,1),-1)>=0]
cls=collections.defaultdict(collections.Counter)
for r,(L,t) in zip(lb.values(),lists): cls[t][r['deckClass']]+=1
C=np.array([cl.index(cls[t].most_common(1)[0][0]) for t in range(K)])
ids=sorted(B); ix={a:i for i,a in enumerate(ids)}; own=[lb[a]['ownerUserId'] if a in lb else a for a in ids]; ow={o:i for i,o in enumerate(sorted(set(own)))}; o=np.array([ow[x] for x in own])
F=np.array([ix[G[k]['firstAgentId']] for k in use]);Q=np.array([ix[G[k]['secondAgentId']] for k in use]);tf=np.array([T[k,0] for k in use]);ts=np.array([T[k,1] for k in use]);y=np.array([G[k]['winnerSeat']==0 for k in use],float)
n=len(ids);O=len(ow); c2=np.where((C==6)&(np.arange(K)!=3),7,C)
# 打ち手×デッキの組ごとの強さも入れる（同じ人でもデッキごとに出来が違う）
pr={};pi=lambda a,t:pr.setdefault((a,t),len(pr)); pf=np.array([pi(a,t) for a,t in zip(F,tf)]);ps=np.array([pi(a,t) for a,t in zip(Q,ts)]);P=len(pr); po=np.array([o[a] for a,t in pr]);pt=np.array([t for a,t in pr])
sp=[O,K,P,1,K*8];cut=np.cumsum(sp)[:-1];V=[.6,.25,.15,10,.12]
def f(x):
    p,d,e,h,M=np.split(x,cut);M=M.reshape(K,8);s=p[po]+d[pt]+e
    z=s[pf]-s[ps]+h+M[tf,c2[ts]]-M[ts,c2[tf]];q=1/(1+np.exp(-z));r=q-y
    L=np.logaddexp(0,z).sum()-(y*z).sum()+sum((v**2).sum()/2/w for v,w in zip((p,d,e,h,M),V))
    gs=np.bincount(pf,r,P)-np.bincount(ps,r,P);gM=M/V[4];np.add.at(gM,(tf,c2[ts]),r);np.add.at(gM,(ts,c2[tf]),-r)
    return L,np.concatenate([np.bincount(po,gs,O)+p/V[0],np.bincount(pt,gs,K)+d/V[1],gs+e/V[2],[r.sum()+h[0]/V[3]],gM.ravel()])
r=minimize(f,np.zeros(sum(sp)),jac=True,method='L-BFGS-B',options=dict(maxiter=800));p,d,e,h,M=np.split(r.x,cut);M=M.reshape(K,8)
print('局',len(G),'使えた',len(use),'調べた',len(S),'型が不明',sum(v==-1 for v in T.values()))
W=np.zeros((K,8,2));H=np.zeros((K,2));np.add.at(W[:,:,0],(tf,c2[ts]),y);np.add.at(W[:,:,1],(tf,c2[ts]),1);np.add.at(W[:,:,0],(ts,c2[tf]),1-y);np.add.at(W[:,:,1],(ts,c2[tf]),1)
nt=W[:,:,1].sum(1);w=W[:,:,1].sum(0);w/=w.sum();print('割合',dict(zip(cl+['他ネメ'],w.round(3))))
sg=lambda z:1/(1+np.exp(-z));R=[]
hi=np.array([ (lb[ids[a]]['rating'] if ids[a] in lb else 0)>=1700 for a in range(n)])
for k in range(K):
    if W[k,6,1]<40: continue
    v=[]
    for j in range(8):
        m=np.flatnonzero((c2==j)&(nt>0));q=nt[m]/nt[m].sum();v.append((q*sg(d[k]+M[k,j]-d[m]-M[m,c2[k]])).sum())
    v=np.array(v);a=((tf==k)&(ts==3)&hi[Q],(ts==k)&(tf==3)&hi[F]);hw=y[a[0]].sum()+(1-y[a[1]]).sum();hn=a[0].sum()+a[1].sum()
    b=(tf==k)&(ts==3);s2=(ts==k)&(tf==3)
    R.append((v[6],k,v,hw,hn,y[b].mean(),(1-y[s2]).mean()))
for v6,k,v,hw,hn,fa,sa in sorted(R,reverse=True):
    A=collections.Counter()
    for a in F[tf==k]: A[o[a]]+=1
    for a in Q[ts==k]: A[o[a]]+=1
    z=W[k,6];nn=W[k].sum(0)
    print(f"型{k:2d} {cl[C[k]]} 打ち手{len(A)}(最多{max(A.values())/sum(A.values()):.0%}) 流行ネメ {z[0]:.0f}/{z[1]:.0f}={z[0]/z[1]:.3f}±{(z[0]/z[1]*(1-z[0]/z[1])/z[1])**.5:.3f} 先{fa:.2f}後{sa:.2f} 1700以上に{hw:.0f}/{hn}={hw/max(hn,1):.2f} | 全{nn[0]/nn[1]:.3f}({nn[1]:.0f}) | 同じ打ち手の推定 ネメ{v6:.3f} 全体{(v*w).sum():.3f} | "+' '.join(f'{x:.2f}' for x in v))
np.savez('an2.npz',tf=tf,ts=ts,y=y,F=F,Q=Q); json.dump(dict(use=use,ids=ids),open('an2.json','w'))
