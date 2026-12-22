import json,gzip,glob,collections,sys,multiprocessing as mp
sys.path.insert(0,'/home/user/swb-ai/selfplay'); import search_duel as sd
C=json.load(open('/home/user/loop/agent_decks.json')); MY=collections.Counter(sd.expand(sd.NIGHTMARE))
def w(f):
    try: d=json.load(gzip.open(f,'rt'))
    except Exception: return []
    m=d['_meta']; N={}
    for fr in d['replayFrames'][::6]:
        for h in ('firstHand','secondHand'):
            for c in fr[h] or []: N[c['cardId']]=c['name'].split('(')[0]
    return [(m['firstAgentId'],d['firstAgentName'],d['firstAgentRating'] or 0,m['winnerSeat']==0,d['secondAgentRating'] or 0,m['finishedAt'],N),(m['secondAgentId'],d['secondAgentName'],d['secondAgentRating'] or 0,m['winnerSeat']==1,d['firstAgentRating'] or 0,m['finishedAt'],{})]
if __name__=='__main__':
    with mp.Pool(2) as P: R=[x for y in P.imap_unordered(w,glob.glob('/home/user/loop/pub/*.gz'),chunksize=40) for x in y]
    N={}; [N.update(x[6]) for x in R]; A=collections.defaultdict(list)
    for x in R: A[x[0]].append(x)
    L=[]
    for a,v in A.items():
        if not C.get(a) or collections.Counter(str(x)[3] for x in C[a] if str(x)[3]!='0').most_common(1)[0][0]!='5': continue
        L.append((max(x[2] for x in v),a,v))
    ex=lambda a,b:1/(1+10**((b-a)/400)); Q=collections.Counter()
    for mx,a,v in sorted(L,key=lambda t:-t[0])[:22]:
        D=collections.Counter(C[a]); r=[x[2] for x in v]; plus={N.get(k,k):n for k,n in (D-MY).items()}; mi={N.get(k,k):n for k,n in (MY-D).items()}
        print(f'最高{mx} 平均{sum(r)/len(r):.0f} {len(v)}局 勝率{sum(x[3] for x in v)/len(v):.2f} 期待{sum(ex(x[2],x[4]) for x in v)/len(v):.2f} {v[0][1][:20]} +{plus} -{mi}')
    print({N.get(k,k):n for k,n in MY.items()})
