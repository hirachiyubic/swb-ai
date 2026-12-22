# 公開の対戦での、ビショップの相手クラス別の勝率（自分のレート帯別）と、エルフに強いデッキの札
import json,gzip,glob,collections
from multiprocessing import Pool
C=json.load(open('/home/user/loopb/agent_decks.json')); cl=lambda d:collections.Counter(str(x)[3] for x in d if str(x)[3]!='0').most_common(1)[0][0] if d else None
N=dict(zip('1234567','エルフ ロイヤル ウィッチ ドラゴン ナイトメア ビショップ ネメシス'.split()))
def w(p):
    try: d=json.load(gzip.open(p,'rt'))
    except Exception: return []
    ids=[d['_meta']['firstAgentId'],d['_meta']['secondAgentId']]; r=[d['firstAgentRating'],d['secondAgentRating']]; o=[]
    for s in (0,1):
        if cl(C.get(ids[s]))=='6' and C.get(ids[1-s]) and cl(C[ids[1-s]])!='6' and d['winnerSeat'] in (0,1): o.append((ids[s],r[s] or 0,r[1-s] or 0,cl(C[ids[1-s]]),d['winnerSeat']==s,s))
    return o
if __name__=='__main__':
    with Pool(2) as P: R=[x for y in P.map(w,glob.glob('/home/user/loopb/pub/*.gz'),chunksize=50) for x in y]
    for nm,f in (('全部',lambda x:1),('自分1500-1600',lambda x:1500<=x[1]<1600),('自分1600-1700',lambda x:1600<=x[1]<1700),('自分1700以上',lambda x:x[1]>=1700)):
        q=[x for x in R if f(x)]; print(nm,len(q),{N[c]:'%d/%d %.0f%% (相手平均%.0f)'%(sum(x[4] for x in k),len(k),100*sum(x[4] for x in k)/len(k),sum(x[2] for x in k)/len(k)) for c in '123457' if (k:=[x for x in q if x[3]==c])})
    A=collections.defaultdict(list)
    for x in R:
        if x[3]=='1': A[x[0]].append(x)
    our=None
    for a,k in sorted(A.items(),key=lambda t:-sum(x[4] for x in t[1])/len(t[1])):
        if len(k)>=15: print(a[:6],'対エルフ %d/%d'%(sum(x[4] for x in k),len(k)),'平均レート%.0f 相手%.0f'%(sum(x[1] for x in k)/len(k),sum(x[2] for x in k)/len(k)))
