# 1局×席ごとの特徴。上位(同じデッキ38枚以上)と自分
import json,gzip,glob,re,collections,pickle,multiprocessing as mp,sys
sys.path.insert(0,'/home/user/swb-ai/selfplay'); import search_duel as D
K=collections.Counter(D.NIGHTMARE)
lb={r['agentId']:r for r in json.load(open('/home/user/w/lb.json'))}
def w(f):
    try: d=json.load(gzip.open(f,'rt'))
    except Exception: return []
    m=d['_m']; F=d['replayFrames']; out=[]
    for s in (0,1):
        a,b=('first','second') if s==0 else ('second','first')
        r=lb.get(m[a+'AgentId']); 
        if not r or sum((K&collections.Counter(r['deckCardIds'])).values())<38 or r['deckClass']!='ナイトメア': continue
        o=lb.get(m[b+'AgentId'])
        R,Ro=d[a+'AgentRating'] or 0,d[b+'AgentRating'] or 0
        g=dict(id=d['gameId'],name=r['name'],seat=s,win=int(m['winnerSeat']==s),R=R,Ro=Ro,opp=o['deckClass'] if o else '?',t=m.get('finishedAt') or '',plays=[],turns=[],mull=None,xpp=[],evo=[],ot=[])
        for l in d['logs']:
            i=l['seq']; fr=F[i]; nx=F[i+1] if i+1<len(F) else d['current']; p=fr[a]; q=fr[b]; t=p['turnCount']; D_=l['description']
            H=fr[a+'Hand'] or []
            if l['seat']!=s:
                if l['actionType']=='end_turn': g['ot'].append((q['turnCount'],q['pp']))
                continue
            if l['actionType']=='mulligan':
                x=re.search(r'(\d) 枚',D_); n=4-(int(x[1]) if x else 0)
                g['mull']=([c['cardId'] for c in H],[c['cardId'] for c in nx[a+'Hand']][:n]); continue
            if 'エクストラPP使用' in D_: g['xpp'].append((t,re.sub(r'(を|で).*','',D_)))
            if '超進化' in D_: g['evo'].append((t,'S',D_.split('を超')[0]))
            elif 'を進化' in D_: g['evo'].append((t,'E',D_.split('を進')[0]))
            if 'をプレイ' in D_ or 'としてプレイ' in D_ or 'でプレイ' in D_: g['plays'].append((t,re.sub(r'(を|で).*','',D_)))
            if l['actionType']=='end_turn':
                me,op=nx[a],nx[b]
                bd=lambda P:[(c['attack'] or 0,c['defense'] or 0,c['keywords'] or '',c['type'],c['cardId']) for c in P['board']]
                g['turns'].append(dict(t=t,pp=p['pp'],mx=p['maxPp'],av=p['availablePp'],life=me['life'],olife=op['life'],hand=me['handCount'],ohand=op['handCount'],ep=me['ep'],sep=me['sep'],bd=bd(me),obd=bd(op),
                    minc=min([c['cost'] for c in H] or [99]),canx=p['canUseExtraPp']))
        # 相手ターン後の体力（次の自分ターン開始）
        prev=None; g['dmg']=[]; g['lost']=[]
        T={x['t']:x for x in g['turns']}
        for l in d['logs']:
            if l['seat']!=s and l['actionType']=='end_turn' or l is d['logs'][-1]:
                nx=F[l['seq']+1] if l['seq']+1<len(F) else d['current']; t=nx[a]['turnCount']
                for tt in (t,t-1):
                    if tt in T and 'nl' not in T[tt] and l['seat']!=s: T[tt]['nl']=nx[a]['life']; T[tt]['nb']=len([1 for c in nx[a]['board'] if c['type']=='follower']); break
        g['end']=(d['current'][a]['life'],d['current'][b]['life'],d['current'][a]['turnCount']); g['last']=d['logs'][-1]['seat']
        out.append(g)
    return out
if __name__=='__main__':
    with mp.Pool(4) as P: R=[x for y in P.imap_unordered(w,glob.glob('/home/user/w/g/*.gz'),chunksize=20) for x in y]
    pickle.dump(R,open('/home/user/w/feat.pkl','wb')); c=collections.Counter(r['name'] for r in R); print(c)
