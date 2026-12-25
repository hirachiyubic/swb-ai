# 先攻用の表: 手元の対局での推定＋上位の残し方（弱い重み）の合計が一番よくなる枚数を、クラスごとに探す
import sys,random,pickle,collections,math,sim2,xfit,json,numpy as np
from nm import NM
fs=['simX11','simX12','s21','s22','s31','s32','s33','s34']; D=xfit.load([f+'.json' for f in fs]); M=xfit.fit(D); print(len(D),'局')
R=[r for r in pickle.load(open('mull2.pkl','rb')) if r['name']!='swbai-nm-11' and r['opp'] in sim2.CL and r['seat']==0]
LAM=float(sys.argv[1]) if len(sys.argv)>1 else .01; C=list(sim2.DECK)
n=collections.Counter(); k=collections.Counter()
for r in R:
    h=collections.Counter(r['H']); q=collections.Counter(r['K'])
    for c in h:
        for o in (sim2.CL[r['opp']],0): n[o,c]+=1; k[o,c]+=q[c]>0
def pr(o,c): g=(k[0,c]+1)/(n[0,c]+2); return (k[o,c]+5*g)/(n[o,c]+5)
rnd=random.Random(1); deck=[c for c,m in sim2.DECK.items() for _ in range(m)]; HS=[rnd.sample(deck,4) for _ in range(1500)]
OUT={}
for o in range(1,8):
    cache={}
    def score(t):
        s=0
        for H in HS:
            K=tuple(sorted(c for c,q in zip(H,sim2.tkeep(t,H)) if q))
            if K not in cache: cache[K]=xfit.val(M,[],K,0,o)+LAM*sum(math.log(pr(o,c)/(1-pr(o,c))) for c in set(K))
            s+=cache[K]
        return s/len(HS)
    t=dict(sim2.TB[o]); b=score(t); b0=b
    while True:
        ch=max(((score({**t,c:v}),c,v) for c in C for v in range(0,min(3,sim2.DECK[c])+1) if v!=t.get(c,0)),key=lambda x:x[0])
        if ch[0]<=b+2e-5: break
        b=ch[0]; t[ch[1]]=ch[2]
    t={c:v for c,v in t.items() if v}; OUT[o]=t; print(sim2.CLN[o-1],'推定%+.2f%%'%(100*(b-b0)),' '.join(NM[str(c)]+'x'+str(t.get(c,0)) for c in C if t.get(c)),'| 今',' '.join(NM.get(str(c),'-')+'x'+str(v) for c,v in sim2.TB[o].items()))
pickle.dump(OUT,open('first_tab.pkl','wb'))
