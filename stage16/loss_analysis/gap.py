import json,numpy as np,math,collections
G=list(json.load(open('games.json')).values()); lb={r['agentId']:r for r in json.load(open('lb.json'))}
Q=400/math.log(10); P=collections.defaultdict(list)
for x in G:
    if x['winnerSeat'] not in(0,1): continue
    a,b=x['firstAgentId'],x['secondAgentId']; d=x['finishedAt'][:10]
    P[a].append((0,x['secondAgentRating'],x['winnerSeat']==0,lb.get(b,{}).get('deckClass'),d)); P[b].append((1,x['firstAgentRating'],x['winnerSeat']==1,lb.get(a,{}).get('deckClass'),d))
def fit(g):
    s,r,y=(np.array([x[i] for x in g],float) for i in range(3)); X=np.c_[np.ones(len(g)),.5-s]; off=(1600-r)/Q; t=np.zeros(2)
    for _ in range(30): p=1/(1+np.exp(-(X@t+off))); H=X.T@(X*(p*(1-p))[:,None])+1e-4*np.eye(2); t+=np.linalg.solve(H,X.T@(y-p))
    return t[1]*Q,np.sqrt(np.linalg.inv(H)[1,1])*Q
name=lambda i:lb.get(i,{}).get('name','')
D=[(i,len(g),*fit(g)) for i,g in P.items() if len(g)>=100 and not name(i).startswith('swbai')]
v=np.array([d[2] for d in D]); e=np.array([d[3] for d in D]); w=1/e**2; m=(w*v).sum()/w.sum(); q=(w*(v-m)**2).sum(); tau2=max(0,(q-len(v)+1)/(w.sum()-(w**2).sum()/w.sum()))
print('100試合以上の他のボット',len(D),'平均の差',m.round(),'±',(1/w.sum())**.5,'ボットごとの本当のばらつき',tau2**.5)
for lab,g in((340,143),): 
    z=(143-m)/math.hypot(39,tau2**.5); print('nm6 340試合 +143±39 は z=',round(z,2)); z=(95-m)/math.hypot(25,tau2**.5); print('全883試合 +95±25 z=',round(z,2))
for c in('ナイトメア','ネメシス','ウィッチ'):
    g=[x for i,h in P.items() if lb.get(i,{}).get('deckClass')==c and not name(i).startswith('swbai') for x in h if x[4]>='2026-12-27']; print(c,len(g),'先攻',f"{np.mean([x[2] for x in g if x[0]==0]):.1%}",'後攻',f"{np.mean([x[2] for x in g if x[0]==1]):.1%}",'差',[round(z) for z in fit(g)])
    if c=='ナイトメア':
        for o in('ネメシス','ウィッチ','ナイトメア','ビショップ'):
            h=[x for x in g if x[3]==o]; print('   対',o,len(h),'先攻',f"{np.mean([x[2] for x in h if x[0]==0]):.1%}",'後攻',f"{np.mean([x[2] for x in h if x[0]==1]):.1%}",'差',[round(z) for z in fit(h)])
        # 強いナイトメアの後攻 対ネメシス
        T=sorted((r for r in lb.values() if r['deckClass']==c and len(P[r['agentId']])>=60),key=lambda r:-r['rating'])[:8]
        for r in T:
            h=P[r['agentId']]; print('   ',r['name'][:24],r['rating'],len(h),'先攻',f"{np.mean([x[2] for x in h if x[0]==0]):.0%}",'後攻',f"{np.mean([x[2] for x in h if x[0]==1]):.0%}",[round(z) for z in fit(h)])
