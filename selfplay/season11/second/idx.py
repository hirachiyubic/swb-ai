import json,gzip,glob,collections,multiprocessing as mp,os
lb=json.load(open('/home/user/sec/raw/lb.json')); LD={a['agentId']:a['deckCardIds'] for a in lb}
C=json.load(open('/home/user/loop/agent_decks.json')); D={**C,**LD}
cls=lambda k: int(collections.Counter(str(x)[3] for x in k if str(x)[3]!='0').most_common(1)[0][0])
def w(f):
    try: d=json.load(gzip.open(f,'rt'))
    except Exception: return None
    m=d.get('_m') or d.get('_meta') or {}
    a=[m.get('firstAgentId'),m.get('secondAgentId')]; k=[D.get(x) for x in a]
    return [f,a,[cls(x) if x and len(x)==40 else 0 for x in k],[d.get('firstAgentRating'),d.get('secondAgentRating')],d.get('winnerSeat'),d.get('turnCount'),d['gameId']]
if __name__=='__main__':
    P=mp.Pool(4); fs=glob.glob('/home/user/sec/raw/g/*')+glob.glob('/home/user/sec/raw/old/g/*')
    R=[r for r in P.imap_unordered(w,fs,chunksize=100) if r]; s={r[6]:r for r in R}; R=list(s.values()); json.dump(R,open('idx.json','w'))
    print(len(fs),len(R),collections.Counter(tuple(c>0 for c in r[2]) for r in R))
    for c,n in ((5,'nm'),(2,'royal')):
        for lo in (0,1700,1800,1900):
            for s in (0,1):
                q=[r for r in R if r[2][s]==c and (r[3][s] or 0)>=lo and r[4] in (0,1)]
                e=sum(1/(1+10**((r[3][1-s]-r[3][s])/400)) for r in q if all(r[3]))/max(1,sum(1 for r in q if all(r[3])))
                print(n,lo,'後攻' if s else '先攻',len(q),'勝率%.3f 期待%.3f'%(sum(r[4]==s for r in q)/max(1,len(q)),e))
