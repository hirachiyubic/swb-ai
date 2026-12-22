import json,collections,gzip,glob,re
lb={r['agentId']:r['deckClass'] for r in json.load(open('/tmp/lad/lb.json'))}
nm=json.load(open('/tmp/lad/H.json'))[1]
ids={s[3]:s[2] for s in json.load(open('/tmp/lad/sim.json')) if s[0]>=1900}
C=collections.defaultdict(lambda:[0,0])
for f in glob.glob('/tmp/lad/g/*.gz'):
    z=json.loads(gzip.open(f,'rt').read()); m=z['_m']
    for s,(a,b) in enumerate((('first','second'),('second','first'))):
        if m[a+'AgentId'] not in ids: continue
        op=lb.get(m[b+'AgentId'],'?')
        for l in z['logs']:
            if l['actionType']=='mulligan' and l['seat']==s:
                x=re.search(r'(\d) 枚',l['description']); n=4-(int(x[1]) if x else 0); F=z['replayFrames']
                h=collections.Counter(c['cardId'] for c in F[l['seq']][a+'Hand']); k=collections.Counter([c['cardId'] for c in F[l['seq']+1][a+'Hand']][:n])
                for c,q in h.items():
                    for j in range(1,q+1): C[op,c,min(j,3)][0]+=k[c]>=j; C[op,c,min(j,3)][1]+=1
CL=['エルフ','ロイヤル','ウィッチ','ドラゴン','ナイトメア','ビショップ','ネメシス']
import sys; sys.path.insert(0,'/home/user/swb-ai/selfplay'); import search_duel as D
T={}
for i,o in enumerate(CL,1):
    t={}
    for c in D.NIGHTMARE:
        a=[C[x,c,1] for x in CL]; glob_=sum(v[0] for v in a)/max(1,sum(v[1] for v in a))
        v=C[o,c,1]; p=(v[0]+4*glob_)/(v[1]+4)
        if p>=.5:
            v2=C[o,c,2]; g2=sum(C[x,c,2][0] for x in CL)/max(1,sum(C[x,c,2][1] for x in CL)); p2=(v2[0]+3*g2)/(v2[1]+3); t[c]=min(D.NIGHTMARE[c],2 if p2>=.5 else 1)
    T[i]=t; print(o,[(nm[str(c)][:6],k) for c,k in t.items()])
json.dump(T,open('/tmp/lad/mullcls.json','w'))
