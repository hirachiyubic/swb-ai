# 上位ナイトメア（1800以上）と自分の、手番ごと・カードごとの使い方の差
import gzip,json,glob,collections,re,sys,multiprocessing as mp,math
C=json.load(open('/home/user/loop/agent_decks.json')); cl=lambda a:(collections.Counter(str(x)[3] for x in C[a] if str(x)[3]!='0').most_common(1)[0][0] if C.get(a) else None)
MINE=collections.Counter()
def w(a):
    f,grp=a; out=[]
    try: d=json.load(gzip.open(f,'rt'))
    except Exception: return out
    m=d['_meta']; ids=[m['firstAgentId'],m['secondAgentId']]; r=[d['firstAgentRating'] or 0,d['secondAgentRating'] or 0]
    for s in (0,1):
        if grp=='own':
            if s!=d['_us']: continue
        else:
            if cl(ids[s])!='5' or r[s]<1800: continue
            if sum((collections.Counter(C[ids[s]])&MY).values())<34: continue
        k=collections.Counter(); T=set(); S=collections.Counter()
        for l in d['logs']:
            if l['seat']!=s or l['actionType'] not in('move','end_turn'): continue
            fr=d['replayFrames'][l['seq']]; p=fr['first' if s==0 else 'second']; o=fr['second' if s==0 else 'first']; t=p['turnCount']; D=re.sub(r'（.*','',l['description']); D=re.sub(r'\(\d+/\d+\)','',D)
            if l['actionType']=='end_turn': T.add(t); S['余りPP']+=p['pp']; continue
            if 'をプレイ' in D or 'として' in D: k[('出',D,t)]+=1
            elif '進化' in D: k[('進',D,t)]+=1
            elif 'アクト' in D: k[('ア',D,t)]+=1
            elif 'リーダーを攻撃' in D:
                k[('攻','顔',t)]+=1
            elif '攻撃' in D: k[('攻','場',t)]+=1
        out.append((grp,s,m['winnerSeat']==s,dict(k),max(T or {0}),r[1-s]))
    return out
sys.path.insert(0,'/home/user/swb-ai/selfplay'); import search_duel as sd
MY=collections.Counter(sd.expand(sd.NIGHTMARE))
if __name__=='__main__':
    runs=sys.argv[1:]; ids=set(re.findall(r'game=([0-9a-f-]{36})',''.join(open(f'/home/user/runs/{k}.log').read() for k in runs)))
    import os
    J=[(f'/home/user/loop/games/{g}.json.gz','own') for g in ids if os.path.exists(f'/home/user/loop/games/{g}.json.gz')]+[(f,'pub') for f in glob.glob('/home/user/loop/pub/*.gz')]
    with mp.Pool(2) as P: R=[x for y in P.imap_unordered(w,J,chunksize=40) for x in y]
    for s in (0,1):
        A=[x for x in R if x[0]=='own' and x[1]==s]; B=[x for x in R if x[0]=='pub' and x[1]==s]; print('=====','先攻' if s==0 else '後攻','自分',len(A),'上位',len(B))
        # カードを出した総数/局と、平均手番
        for kind in ('出','進','ア','攻'):
            def agg(X):
                c=collections.Counter();tt=collections.Counter();sq=collections.Counter()
                for x in X:
                    q=collections.Counter()
                    for (kk,D,t),n in x[3].items():
                        if kk==kind: q[D]+=n; tt[D]+=n*t
                    c.update(q); sq.update({D:n*n for D,n in q.items()})
                return c,tt,sq
            ca,ta,sa=agg(A);cb,tb,sb=agg(B); L=[]
            for D in set(ca)|set(cb):
                a,b=ca[D]/len(A),cb[D]/len(B)
                if max(a,b)<.12: continue
                va=sa[D]/len(A)-a*a; vb=sb[D]/len(B)-b*b; z=(a-b)/math.sqrt(va/len(A)+vb/len(B)+1e-6); L.append((abs(z),z,D,a,b,ta[D]/ca[D] if ca[D] else 0,tb[D]/cb[D] if cb[D] else 0))
            for _,z,D,a,b,x,y in sorted(L,reverse=True)[:14]: print(f'{kind} z{z:+.1f} 自分{a:.2f}/局(平均T{x:.1f}) 上位{b:.2f}(T{y:.1f}) {D}')
