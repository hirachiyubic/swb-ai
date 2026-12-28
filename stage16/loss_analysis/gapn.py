import json,numpy as np,math
G=[json.loads(l) for l in open('/home/user/w/an/games.jsonl')]; Q=400/math.log(10)
def one(g):
    r=np.array([a['rate'] for a in g],float);y=np.array([a['win'] for a in g],float);t=0
    for _ in range(40): p=1/(1+np.exp(-(t+(1600-r)/Q)));h=(p*(1-p)).sum()+.01;t+=(y-p).sum()/h
    return f'{1600+t*Q:.0f}±{Q/h**.5:.0f} ({int(y.sum())}-{int(len(y)-y.sum())}, 相手平均{r.mean():.0f})'
for c,n in((7,'ネメシス'),(3,'ウィッチ'),(5,'ナイトメア'),(6,'ビショップ'),(1,'エルフ'),(2,'ロイヤル')):
    print(n,'先攻',one([a for a in G if a['cls']==c and a['seat']==0]),'後攻',one([a for a in G if a['cls']==c and a['seat']==1]))
