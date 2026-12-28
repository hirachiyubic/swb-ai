import json,collections,numpy as np
G=[json.loads(l) for l in open('/home/user/w/an/games.jsonl')]; S=[a for a in G if a['seat']==1]
# エクストラPPをいつ使ったか（使用済みになった手番）
def used(a,k):
    for t in a['T']:
        if t[k]: return t['t']//2+1
    return None
print(collections.Counter(a['end']['t'] for a in S if a['win']).most_common(3), S[0]['T'][0]['t'])
for k in('xe','xl'):
    c=collections.Counter((used(a,k),a['win']) for a in S); ks=sorted({x[0] for x in c},key=lambda z:(z is None,z)); print(k,[(q,c[q,True],c[q,False]) for q in ks])
# 手番の終わりに余らせたPP
def turns(a):
    D=collections.OrderedDict()
    for t in a['T']: D.setdefault(t['t'],[]).append(t)
    return D
for s in(0,1):
    W=collections.defaultdict(list)
    for a in G:
        if a['seat']!=s: continue
        for t,L in turns(a).items(): W[t//2+1].append(L[-1]['pp'])
    print('席',s,'番ごとの最後の場面で残っていたPP平均（最後の札を出す前を含まない）',{k:round(np.mean(v),2) for k,v in W.items() if len(v)>30})
# 進化・超進化を使った番
for s in(0,1):
    g=[a for a in G if a['seat']==s]
    fe=[]; fs=[]
    for a in g:
        for t in a['T']:
            if t['ep']<2: fe.append(t['t']//2+1); break
        for t in a['T']:
            if t['sep']<2: fs.append(t['t']//2+1); break
    print('席',s,'最初の進化',sorted(collections.Counter(fe).items()),'最初の超進化',sorted(collections.Counter(fs).items()))
# 番の始めの場の差・体力差・手札差（勝ち負け別）
for s in(0,1):
  for w in(True,False):
    R=[]
    for n in range(1,10):
        q=[L[0] for a in G if a['seat']==s and a['win']==w for t,L in turns(a).items() if t//2+1==n]
        if len(q)>20: R.append((n,len(q),'体力',round(np.mean([x['hp'] for x in q]),1),round(np.mean([x['ohp'] for x in q]),1),'場',round(np.mean([len(x['bd']) for x in q]),1),round(np.mean([len(x['obd']) for x in q]),1),'手札',round(np.mean([x['hand'] for x in q]),1),round(np.mean([x['ohand'] for x in q]),1),'v',round(np.mean([x['v'] for x in q]),2)))
    print('席',s,'勝' if w else '負'); [print('  ',r) for r in R]
