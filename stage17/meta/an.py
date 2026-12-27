import json,collections,numpy as np
from scipy.optimize import minimize
lb={r['agentId']:r for r in json.load(open('lb.json')) if len(r['deckCardIds'])==40}
G=[g for g in json.load(open('games.json')).values() if g['firstAgentId'] in lb and g['secondAgentId'] in lb]
C={a:collections.Counter(r['deckCardIds']) for a,r in lb.items()}
nm={c['cardId']:c['name'] for r in lb.values() for c in r['deckCards']}
# 型分け: 登録の多い順に中心を決め、25枚以上重なれば同じ型
gn=collections.Counter()
for g in G: gn[g['firstAgentId']]+=1; gn[g['secondAgentId']]+=1
cent=[];T={}
for a in sorted(lb,key=lambda a:-gn[a]):
    best=max(((sum((C[a]&C[c]).values()),i) for i,c in enumerate(cent) if lb[c]['deckClass']==lb[a]['deckClass']),default=(0,0))
    if best[0]>=26: T[a]=best[1]
    else: cent.append(a); T[a]=len(cent)-1
K=len(cent); ids=list(lb); ix={a:i for i,a in enumerate(ids)}; t=np.array([T[a] for a in ids])
size=np.bincount(t,minlength=K)
F=np.array([ix[g['firstAgentId']] for g in G]);S=np.array([ix[g['secondAgentId']] for g in G]);y=np.array([g['winnerSeat']==0 for g in G],float)
cl=['エルフ','ロイヤル','ウィッチ','ドラゴン','ナイトメア','ビショップ','ネメシス'];c=np.array([cl.index(lb[a]['deckClass']) for a in ids])
n=len(ids)
def unpack(x): return x[:n],x[n],x[n+1:].reshape(K,7)
def f(x):
    th,h,M=unpack(x); z=th[F]-th[S]+h+M[t[F],c[S]]-M[t[S],c[F]]
    p=1/(1+np.exp(-z)); L=np.logaddexp(0,z).sum()-(y*z).sum()+.5*(th**2).sum()/1.0+.5*(M**2).sum()/.25
    r=p-y; gt=np.bincount(F,r,n)-np.bincount(S,r,n)+th; gM=M/.25
    np.add.at(gM,(t[F],c[S]),r); np.add.at(gM,(t[S],c[F]),-r)
    return L,np.concatenate([gt,[r.sum()],gM.ravel()])
r=minimize(f,np.zeros(n+1+7*K),jac=True,method='L-BFGS-B',options=dict(maxiter=500)); th,h,M=unpack(r.x)
print(len(G),'games first adv logit',h,'types',K)
raw=np.zeros((K,7,2));exp=np.zeros((K,7))
# 相性を除いた強さだけの期待値と比べる
for i in range(len(G)):
    a,b=F[i],S[i]; e=1/(1+np.exp(-(th[a]-th[b]+h)))
    raw[t[a],c[b]]+= [y[i],1]; exp[t[a],c[b]]+=e; raw[t[b],c[a]]+=[1-y[i],1]; exp[t[b],c[a]]+=1-e
top=th[c==6]; 
rows=[]
for k in range(K):
    w,m=raw[k,6]
    if m<40: continue
    mem=[ids[i] for i in range(n) if t[i]==k]; 
    al=raw[k].sum(0); nn=raw[k][:6].sum(0)
    rows.append((M[k,6],k,w,m,exp[k,6],al,nn,mem))
pw=np.array([raw[:,j,1].sum() for j in range(7)]);print('相手の割合',dict(zip(cl,(pw/pw.sum()).round(3))))
for m6,k,w,m,e,al,nn,mem in sorted(rows,key=lambda r:-r[2]/r[3]):
    b=sorted(mem,key=lambda a:-lb[a]['rating'])
    print(f"型{k} {lb[cent[k]]['deckClass']} 人数{len(mem)} | 対ネメ {w:.0f}/{m:.0f}={w/m:.3f}±{(w/m*(1-w/m)/m)**.5:.3f} 強さからの期待{e/m:.3f} | 全体{al[0]/al[1]:.3f} ネメ以外{nn[0]/nn[1]:.3f} n={al[1]:.0f} | "+' '.join(f"{cl[j][:2]}{raw[k,j,0]/max(raw[k,j,1],1):.2f}" for j in range(7)))
    print('    ',[(lb[a]['name'][:22],lb[a]['rating']) for a in b[:4]],'/',' '.join(nm[x] for x,_ in C[cent[k]].most_common(9)))
import pickle;pickle.dump(dict(ids=ids,t=t,cent=cent,th=th,h=h,M=M,raw=raw,exp=exp),open('an.pkl','wb'))
