# early.py : 公開対局のナイトメアで、早いターンの行動ごとに「レートから見た期待より何%多く勝ったか」を出し、自分の使用率と並べる
import json,gzip,glob,collections,math,re,sys,multiprocessing as mp
C=json.load(open('/home/user/loop/agent_decks.json')); sys.path.insert(0,'/home/user/swb-ai/selfplay'); import search_duel as sd
MY=collections.Counter(sd.expand(sd.NIGHTMARE)); SINCE='2026-12-22T14:'
def w(a):
    f,own=a
    try: d=json.load(gzip.open(f,'rt'))
    except Exception: return []
    m=d['_meta']; o=[]
    for s in (0,1):
        if own and d['_us']!=s: continue
        if own and (m.get('finishedAt') or '')<SINCE: continue
        k=C.get(m['firstAgentId' if s==0 else 'secondAgentId'])
        if not own and (not k or sum((collections.Counter(k)&MY).values())<34): continue
        r=[d['firstAgentRating'],d['secondAgentRating']]
        if not all(r): continue
        A=set()
        for l in d['logs']:
            if l['seat']!=s or l['actionType']!='move': continue
            t=(d['replayFrames'][l['seq']]['turnCount']+1)//2 if s else d['replayFrames'][l['seq']]['turnCount']//2+1
            if t<=7:
                x=re.sub(r'（.*','',l['description']); x=re.sub(r'で.*(を攻撃|ーを攻撃).*','',x) if '攻撃' in x else x
                if '攻撃' in l['description']: x='顔攻撃' if 'リーダー' in l['description'] else '盤面攻撃'
                A.add((t,x))
        o.append((s,int(m['winnerSeat']==s)-1/(1+10**((r[1-s]-r[s])/400)),A,max(r[s],0)))
    return o
if __name__=='__main__':
    P=mp.Pool(2); R=[x for y in P.imap_unordered(w,[(f,0) for f in glob.glob('/home/user/loop/pub/*.gz')],chunksize=50) for x in y]; U=[x for y in P.imap_unordered(w,[(f,1) for f in glob.glob('/home/user/loop/games/*.gz')],chunksize=50) for x in y]
    for s in (0,1):
        Q=[r for r in R if r[0]==s]; V=[r for r in U if r[0]==s]; n=len(Q); mu=sum(r[1] for r in Q)/n; print('=====','後攻' if s else '先攻',n,len(V),'平均%.3f'%mu)
        c=collections.defaultdict(list); u=collections.Counter(x for r in V for x in r[2])
        for r in Q:
            for x in r[2]: c[x].append(r[1])
        L=[]
        for x,v in c.items():
            k=len(v)
            if k<60: continue
            g=sum(v)/k-(mu*n-sum(v))/(n-k); se=.48*math.sqrt(1/k+1/(n-k)); L.append((g/se,g,x,k/n,u[x]/len(V)))
        for z,g,x,a,b in sorted(L)[:14]+sorted(L)[-18:]: print('z%+.1f 差%+.3f T%d %s 上位等%.2f 自分%.2f'%(z,g,x[0],x[1],a,b))
