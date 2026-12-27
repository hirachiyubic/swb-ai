"""python leaksum.py OUT  損は、種 A で最善を選び種 B で採点（逆も）した差。勝率ポイント = 形勢の差 x 50"""
import json,glob,sys,numpy as np
R=[json.loads(l) for f in glob.glob(sys.argv[1]+'.?.jsonl') for l in open(f)]; print('局面',len(R),'対局',len({r['g'] for r in R}),'手の数',np.mean([len(r['acts']) for r in R]).round(1))
def cands(r):
    a=r['acts']; lg=np.array(r['lg']); o=[a[i] for i in np.argsort(-lg)]
    return {'方策の1手':[o[0]],'方策の上位3':o[:3],'方策の上位5':o[:5],'方策の上位8':o[:8],'先読み4/16の手':[r['pick']['s']],'先読み32/128の手':[r['pick']['rk']],'先読み32/512の手':[r['pick']['wide']],'軽い版の候補':r['lc'] or [r['pick']['light']],'軽い版の手':[r['pick']['light']]}
S={}
for r in R:
    ix={a:i for i,a in enumerate(r['acts'])}; A,B=np.array(r['A']),np.array(r['B']); M=(A+B)/2
    for k,c in cands(r).items():
        c=[ix[a] for a in c if a in ix]; l=0
        for x,y in ((A,B),(B,A)): l+=(y[x.argmax()]-y[c[int(x[c].argmax())]])*25
        S.setdefault(k,[]).append((r['g'],l,int(M.max()-M[c].max()>1e-9),M.max()-M[c].max()))
for k,v in S.items():
    l=np.array([x[1] for x in v]); print(f"{k:12s} 漏れ {np.mean([x[2] for x in v]):5.1%}  1手の損 {l.mean():+.2f} ±{l.std()/len(l)**.5:.2f} 点  見かけ4点以上の漏れ {np.mean([x[3]*50>4 for x in v]):.1%}")
print('32/128と32/512で手が違う',np.mean([r['pick']['rk']!=r['pick']['wide'] for r in R]).round(3),'32/128の候補数/全手',np.mean([r['nq']['rk']/len(r['acts']) for r in R if r['nq']['rk']]).round(2),'q無し',sum(r['nq']['rk']==0 for r in R))
for k in ('rk','light'):
    w=[np.array([r['A'],r['B']]).mean(0) for r in R]; d=np.array([(w[i][r['acts'].index(r['pick'][k])]-w[i][r['acts'].index(r['pick']['pol'])])*50 for i,r in enumerate(R)]); print(k,'− 方策の1手',d.mean().round(2),'±',(d.std()/len(d)**.5).round(2))
