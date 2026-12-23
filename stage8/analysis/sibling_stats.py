import json,glob,numpy as np
R=[r for f in glob.glob('/home/user/an3_?.json') for r in json.load(open(f))]
print('decisions',len(R),'rollouts',sum(len(r['q']) for r in R)*128)
rng=np.random.default_rng(0)
def stats(R,sel):
    X={k:[] for k in('q','v0','v1','h1','h2')};top=[]
    for r in R:
        n=len(r['q']);idx=range(n) if sel=='all' else range(2)
        for i in idx:
            for j in idx:
                if i<j:
                    for k in X: X[k].append(r[k][i]-r[k][j])
    X={k:np.array(v) for k,v in X.items()};h=(X['h1']+X['h2'])/2
    c=lambda a,b:(a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())
    rel=c(X['h1'],X['h2']);rel=2*rel/(1+rel)
    o={'n':len(h),'rel':rel,'true_sd':np.sqrt(max(0,(X['h1']*X['h2']).mean()))}
    for k in('q','v0','v1'):
        o['c_'+k]=c(X[k],h);o['ct_'+k]=c(X[k],h)/np.sqrt(max(rel,1e-6))
        o['sd_'+k]=X[k].std(); o['sign_'+k]=((X[k]>0)==(h>0)).mean()
    return o
for sel in('top2','all'):
    o=stats(R,sel);B=[stats([R[i] for i in rng.integers(0,len(R),len(R))],sel) for _ in range(400)]
    print(sel);[print('  ',k,round(float(v),3),np.round(np.nanquantile([b[k] for b in B],[.05,.95]),3)) for k,v in o.items()]
    d=[b['c_v1']-b['c_v0'] for b in B];print('   v1-v0 corr',np.round(np.quantile(d,[.05,.5,.95]),3))
m=[(np.mean(r['v0']),np.mean(r['v1']),np.mean(np.array(r['h1'])+r['h2'])/2) for r in R];m=np.array(m);print('between positions corr with rollouts v0,v1',np.corrcoef(m.T)[2,:2])
# 3つのうち選んだものの平均勝ち、最善（別の半分で評価）
def pick(k): return np.mean([np.array(r['h2'])[np.argmax(r[k])] for r in R])
print('mean outcome by picking max of q,v0,v1,h1(rollout64):',{k:round(pick(k),4) for k in('q','v0','v1','h1')})
g=[np.array(r['h2'])[np.argmax(r['h1'])]-np.array(r['h2'])[np.argmax(r['q'])] for r in R];print('gain rollout-pick over q-pick',np.mean(g),'+-',np.std(g)/len(g)**.5)
