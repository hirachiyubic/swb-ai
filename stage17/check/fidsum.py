import pickle,collections
X=collections.defaultdict(list)
for i in range(3):
    for k,v in pickle.load(open(f'fid{i}.pkl','rb')).items(): X[k]+=v
for k,v in sorted(X.items(),key=lambda z:-len(z[1])):
    w=[r for r in v if not r[4]]
    if len(v)<8: continue
    bad=collections.Counter();e=[]
    for s,me,op,ds,ch,b4 in w:
        a,b=s['players'][0],s['players'][1]
        D=dict(自体力=a['hp']-me['life'],敵体力=b['hp']-op['life'],PP=a['pp']-me['pp'],手札=len(a['hand'])-me['handCount'],自場=len(a['board'])-len(me['board']),敵場=len(b['board'])-len(op['board']))
        for q,z in D.items():
            if z: bad[q]+=1; e.append((ds[:40],q,z))
    print(k,'数',len(v),'比べた',len(w),dict(bad),e[:2])
