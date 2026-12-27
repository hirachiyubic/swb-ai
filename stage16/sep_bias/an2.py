import json,glob,numpy as np
X=[json.loads(l) for f in glob.glob('b*.jsonl') for l in open(f)]
print(len(X),'使えた',sum(x[5][0] for x in X),'自然に使った',sum(x[6][0] for x in X))
X=[x for x in X if x[5][0] and not x[4][0]]
def row(n,L):
    if len(L)<60: return
    h=np.array([x[4][1:] for x in L])*50; u=np.array([x[5][1:] for x in L])*50; s=lambda z:f'{z.mean():6.1f}±{z.std()/len(z)**.5:.1f}'
    print(f'{n:22s} n={len(L):5d} 残す−切る: 見積もり{s(h[:,0]-u[:,0])} 実際{s(h[:,1]-u[:,1])} 残す側のひいき{s((h[:,0]-u[:,0])-(h[:,1]-u[:,1]))} | 偏り 残す{s(h[:,0]-h[:,1])} 切る{s(u[:,0]-u[:,1])}')
row('all',X)
for q in(0,1): row(['先攻','後攻'][q],[x for x in X if x[1]==q])
for s in(1,2): row(f'残り{s}',[x for x in X if x[3]==s])
for a,b in((10,13),(14,15),(16,99)): row(f'手番{a}-{b}',[x for x in X if a<=x[2]<=b])
row('自然なら残す',[x for x in X if not x[6][0]]); row('自然なら切る',[x for x in X if x[6][0]])
Z=[x for x in X if not x[6][0]]
