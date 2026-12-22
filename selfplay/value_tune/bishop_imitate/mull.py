import json,collections,gzip,glob,re
from collections import Counter
lb={r['agentId']:r for r in json.load(open('lb.json'))}; nm=json.load(open('names.json')); D=json.load(open('decks.json')); CR=json.load(open('/home/user/swb-ai/data/crests.json'))
CL=['エルフ','ロイヤル','ウィッチ','ドラゴン','ナイトメア','ビショップ','ネメシス']
C=collections.defaultdict(lambda:[0,0]); W=collections.defaultdict(lambda:[0,0]); cr=Counter(); mis=Counter(); ng=0; per=Counter()
for f in glob.glob('g/*.gz'):
    z=json.loads(gzip.open(f,'rt').read()); m=z['_m']
    if (m['firstAgentRating'] if m['firstAgentId']==m['_b'] else m['secondAgentRating'])<1800: continue
    ng+=1; F=z['replayFrames']
    for fr in F[::6]:
        for s in('first','second'):
            for c in fr[s].get('crests') or []: (cr if c['name'].replace('クレスト：','') in CR else mis)[c['name']]+=1
    for s,(a,b) in enumerate((('first','second'),('second','first'))):
        if m[a+'AgentId']!=m['_b']: continue
        op=lb.get(m[b+'AgentId'],{}).get('deckClass','?'); per[lb[m['_b']]['name']]+=1
        for l in z['logs']:
            if l['actionType']=='mulligan' and l['seat']==s:
                x=re.search(r'(\d) 枚',l['description']); n=4-(int(x[1]) if x else 0)
                h=Counter(c['cardId'] for c in F[l['seq']][a+'Hand']); k=Counter([c['cardId'] for c in F[l['seq']+1][a+'Hand']][:n])
                win=z['_m']['winnerSeat']==s
                for c,q in h.items():
                    W[c,k[c]>0][0]+=win; W[c,k[c]>0][1]+=1
                    for j in range(1,q+1): C[op,c,min(j,3)][0]+=k[c]>=j; C[op,c,min(j,3)][1]+=1
print(ng,per); print('対応なしの紋章',mis); print('あり',cr.most_common(12))
al=sorted(set(D['kin'])|set(D['exA'])|set(D['g9'])|set(D['exB']))
g=lambda c,j:(sum(C[x,c,j][0] for x in CL),sum(C[x,c,j][1] for x in CL))
T={}
for c in al:
    a=g(c,1);b=g(c,2); r=[f"{C[o,c,1][0]/max(1,C[o,c,1][1]):.2f}" for o in CL]
    kw,kn=W[c,True];rw,rn=W[c,False]
    print(nm[str(c)][:9].ljust(10,'　'),f"1枚目{a[0]/max(1,a[1]):.2f}({a[1]}) 2枚目{b[0]/max(1,b[1]):.2f}",r,f"勝率 残{kw/max(1,kn):.2f} 戻{rw/max(1,rn):.2f}")
for i,o in enumerate(CL,1):
    T[i]={}
    for c in al:
        a=g(c,1);p0=a[0]/max(1,a[1]);v=C[o,c,1];p=(v[0]+6*p0)/(v[1]+6)
        if p>=.5:
            b=g(c,2);q0=b[0]/max(1,b[1]);v=C[o,c,2];T[i][c]=2 if (v[0]+4*q0)/(v[1]+4)>=.5 else 1
json.dump(T,open('mull.json','w'));print({CL[i-1]:{nm[str(c)][:5]:n for c,n in t.items()} for i,t in T.items()})
