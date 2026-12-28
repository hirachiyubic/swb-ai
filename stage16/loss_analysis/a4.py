# 倒された番：直前の自分の番の終わりの体力と、相手の打点。防げたか
import json,collections,numpy as np
G=[json.loads(l) for l in open('/home/user/w/an/games.jsonl')]
for s in(0,1):
    g=[a for a in G if a['seat']==s and not a['win']]; R=[]
    for a in g:
        l=a['T'][-1]; R.append((l['hp'],(l['v']+1)/2,l['t']//2+1,len(l['bd']),len(l['obd'])))
    h=np.array([r[0] for r in R]); v=np.array([r[1] for r in R])
    print('席',s,'負け',len(g),'最後の自分の番の終わりの体力 分布',np.percentile(h,[10,25,50,75,90]),'10以上から倒された',np.mean(h>=10).round(2),'見込み50%以上なのに次の番で負け',np.mean(v>=.5).round(2),'30-50%',np.mean((v>=.3)&(v<.5)).round(2))
    # 形勢が最後に五分以上だった番と、そこから負けまでの手番
    z=[]
    for a in g:
        q=[t['t'] for t in a['T'] if t['v']>=0]; z.append((a['T'][-1]['t']-(q[-1] if q else -2))//2)
    print('  最後に五分以上だった番から負けまでの手番数',sorted(collections.Counter(z).items()))
