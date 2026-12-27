# キマイラウィッチが実際に使われた対局を、新しい対局も足して集める
import json,time,urllib.request,urllib.error,os,gzip,collections
from concurrent.futures import ThreadPoolExecutor
src=open('an2.py').read().split("use=[k for k")[0]; exec(src)
B9='https://api.sv-ai-arena.dev/api'
def get(u):
    for i in range(4):
        try:
            r=urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'python-client','Accept-Encoding':'gzip'}),timeout=40);b=r.read()
            return json.loads(gzip.decompress(b) if r.headers.get('Content-Encoding')=='gzip' else b)
        except urllib.error.HTTPError as e:
            if e.code in(403,404,409): return None
            time.sleep(3*(i+1))
        except Exception: time.sleep(3*(i+1))
A=collections.Counter((G[k]['firstAgentId'],G[k]['secondAgentId'])[s] for (k,s),t in T.items() if t==9)
print([(lb[a]['name'] if a in lb else a,n) for a,n in A.most_common()])
last=max(g['finishedAt'] for g in G.values()); W={k for (k,s),t in T.items() if t==9}; new={}
for a in A:
    for p in range(1,4):
        d=get(f'{B9}/agents/{a}/games?status=finished&page={p}&pageSize=100')
        if not d: break
        f=[g for g in d['games'] if g['finishedAt']>last and g.get('winnerSeat') in(0,1)]
        for g in f: new[g['gameId']]=g
        if len(f)<100: break
print('既知',len(W),'新しい',len(new)); G.update(new)
L9=lists
def one(k):
    fn=f'g9/{k}.gz'
    if os.path.exists(fn): return
    if os.path.exists(f'g/{k}.gz'): s=json.load(gzip.open(f'g/{k}.gz','rt'))
    else: s=get(f'{B9}/games/{k}/spectate'); time.sleep(.2)
    if not s or not s.get('handsRevealed'): return
    dk=[];ty=[]
    for h in('firstHand','secondHand'):
        c=collections.Counter()
        for f in s['replayFrames']:
            for i,v in collections.Counter(x['cardId'] for x in f[h] or [] if x['cardId']<90000000).items(): c[i]=max(c[i],v)
        q=max((sum(min(v,L[i]) for i,v in c.items())/max(1,sum(c.values())),-n) for n,(L,t) in enumerate(lists)); dk.append(sorted(lists[-q[1]][0].elements())); ty.append(int(lists[-q[1]][1]))
    if 9 not in ty: return
    s['_meta']=dict(G[k],decks=dk,types=ty,exp=[t==9 for t in ty])
    with gzip.open(fn+'.t','wt',compresslevel=4) as f: f.write(json.dumps(s,ensure_ascii=False))
    os.replace(fn+'.t',fn)
with ThreadPoolExecutor(4) as ex: list(ex.map(one,W|set(new)))
print('DONE',len(os.listdir('g9')))
