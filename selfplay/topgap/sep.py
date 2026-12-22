# 後攻の超進化：T6とT7で続けて使うか、残すか。上位の中での勝敗（相手とのレート差を差し引く）
import pickle,collections,math
R=pickle.load(open('feat.pkl','rb')); US={'swbai-nm-lethal','swbai-teacher-nm'}; E=lambda r:1/(1+10**((r['Ro']-r['R'])/400)); m=lambda v:sum(v)/len(v) if v else float('nan')
for lab,G in (('自分',[r for r in R if r['name'] in US and r['t']>='2026-12-22T14']),('上位',[r for r in R if r['name'] not in US and r['R']>=1850])):
    for s in (0,1):
        t0=7-s; X=[r for r in G if r['seat']==s and r['end'][2]>=t0+2]; c=collections.defaultdict(list)
        for r in X:
            u=[e[0] for e in r['evo'] if e[1]=='S']; k='連続で使う' if u.count(t0)+u.count(t0+1)>=2 else ('1回目だけ' if t0 in u else ('2ターン目に1回' if t0+1 in u else 'どちらも使わない')); c[k].append(r['win']-E(r))
        print(lab,'後攻' if s else '先攻',len(X),{k:'%.2f 期待との差%+.3f±%.3f (%d)'%(len(v)/len(X),m(v),.96/len(v)**.5,len(v)) for k,v in c.items()})
        if s:
            c=collections.defaultdict(list)
            for r in [r for r in G if r['seat']==1 and r['end'][2]>=5]: c[r['xpp'][0][0] if r['xpp'] else 99].append(r['win']-E(r))
            print('  EXPP',{k:'%+.3f±%.3f(%d)'%(m(v),.96/len(v)**.5,len(v)) for k,v in sorted(c.items()) if len(v)>7})
