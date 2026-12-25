import json,gzip,glob,re,collections,pickle,multiprocessing as mp
lb={r['agentId']:r for r in json.load(open('lb.json'))}; idx=json.load(open('index.json'))
def w(f):
    try: d=json.load(gzip.open(f,'rt'))
    except Exception: return []
    m=d['_m']; F=d['replayFrames']; out=[]
    for s in (0,1):
        a,b=('first','second') if s==0 else ('second','first'); r=lb.get(m[a+'AgentId']); o=lb.get(m[b+'AgentId'])
        if not r or r['name'] not in m['_f']: continue
        for l in d['logs']:
            if l['seat']==s and l['actionType']=='mulligan':
                i=l['seq']; H=[c['cardId'] for c in F[i][a+'Hand'] or []]; nx=F[i+1] if i+1<len(F) else d['current']
                x=re.search(r'(\d) ?枚',l['description']); n=4-(int(x[1]) if x else 0); K=[c['cardId'] for c in nx[a+'Hand']][:n]
                ids=[c['cardId'] for c in (o or {}).get('deckCards',[])] if False else (o or {}).get('deckCardIds',[])
                out.append(dict(g=d['gameId'],name=r['name'],seat=s,win=int(m['winnerSeat']==s),R=d[a+'AgentRating'] or 0,Ro=d[b+'AgentRating'] or 0,opp=o['deckClass'] if o else '?',H=H[:4],K=K,turns=d['current'][a]['turnCount'],t=m.get('finishedAt'))); break
    return out
if __name__=='__main__':
    with mp.Pool(2) as P: R=[x for y in P.imap_unordered(w,glob.glob('g/*.gz'),chunksize=20) for x in y]
    pickle.dump(R,open('mull2.pkl','wb')); c=collections.defaultdict(lambda:[0,0,0])
    for r in R: c[r['name']][0]+=1; c[r['name']][1]+=r['win']; c[r['name']][2]+=len(r['K'])
    for k,v in c.items(): print(k,v[0],'勝率%.2f'%(v[1]/v[0]),'残す枚数%.2f'%(v[2]/v[0]))
