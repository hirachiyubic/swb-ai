import json,collections,math,numpy as np
G=[json.loads(l) for l in open('/home/user/w/an/games.jsonl')]
CN={1:"エルフ",2:"ロイヤル",3:"ウィッチ",4:"ドラゴン",5:"ナイトメア",6:"ビショップ",7:"ネメシス"}
def wl(g): w=sum(a['win'] for a in g); n=len(g); return f'{w}-{n-w} {w/max(n,1):.0%}±{(w/n*(1-w/n)/n)**.5 if n else 0:.0%}'
print('全体',wl(G)); 
for s in(0,1):
    print('先攻' if s==0 else '後攻',wl([a for a in G if a['seat']==s]),{CN[c]:wl([a for a in G if a['seat']==s and a['cls']==c]) for c in CN})
for s in(0,1): print('強さ別',s,[(lo,wl([a for a in G if a['seat']==s and lo<=a['rate']<hi])) for lo,hi in((0,1500),(1500,1600),(1600,1700),(1700,1800),(1800,3000))])
# 相手レートを合わせた先攻後攻の差（ロジスティック）
r=np.array([a['rate'] for a in G],float); y=np.array([a['win'] for a in G],float); s=np.array([a['seat'] for a in G],float); X=np.c_[np.ones(len(G)),s,(1600-r)/400*math.log(10)]
b=np.zeros(3)
for _ in range(30): p=1/(1+np.exp(-X@b)); H=X.T@(X*(p*(1-p))[:,None]); b+=np.linalg.solve(H,X.T@(y-p))
se=np.sqrt(np.diag(np.linalg.inv(H))); print('後攻のレート差',b[1]*400/math.log(10),'±',se[1]*400/math.log(10),'レートの効き',b[2],se[2])
# 決着ターン
for s in(0,1):
    for w in(True,False): 
        g=[a for a in G if a['seat']==s and a['win']==w]; print(s,w,'終わりの手番(相手含む)',np.percentile([a['end']['t'] for a in g],[10,50,90]),'自分の体力の終わり',collections.Counter('<=0' if a['end']['hp']<=0 else '>0' for a in g))
# 形勢の動き：手番の最初の価値（席別、勝敗別）
for s in(0,1):
    g=[a for a in G if a['seat']==s]; tt=sorted({t['t'] for a in g for t in a['T']})
    for t in tt[:12]:
        q=[(next(z['v'] for z in a['T'] if z['t']==t),a['win']) for a in g if any(z['t']==t for z in a['T'])]
        if len(q)<20: continue
        v=np.array([x[0] for x in q]); w=np.array([x[1] for x in q]); print('席',s,'番',t//2+1,'試合',len(q),f'モデルの見込み {(v.mean()+1)/2:.0%} 実際 {w.mean():.0%} ±{w.std()/len(w)**.5:.0%}  見込みと勝敗の相関 {np.corrcoef(v,w)[0,1]:.2f}')
