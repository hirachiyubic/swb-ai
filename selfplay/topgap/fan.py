import json,sys,numpy as np
P=[];S=0;pol=np.zeros(3)
for s in sys.argv[1:]:
    d=json.load(open(f'fast_{s}.json')); P+=d['pairs']; S+=d['same']['n']; pol+=d['pol']
d=np.array([b-a for a,b,*_ in P]); a=np.array([p[0] for p in P]); seat=np.array([p[5] for p in P]); cl=np.array([p[6] for p in P])
print('違う手札の割合 %.2f'%(len(P)/(len(P)+S)),'方策のマリガンの一致 表%.2f 上位流%.2f'%(pol[1]/pol[0],pol[2]/pol[0]))
f=lambda n,m:print(n,m.sum(),'組 表 %.3f 差 %+.3f±%.3f'%(a[m].mean(),d[m].mean(),1.96*d[m].std()/m.sum()**.5))
f('全部',d<9); f('先攻',seat==0); f('後攻',seat==1); [f('相手'+str(c),cl==c) for c in range(1,8)]
