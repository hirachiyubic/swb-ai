# 各対局で実際に使われた札を調べる。全局は取らず、同じ人の前後の対局が同じ型なら間は同じとみなし、違えば境目まで二分する
import json,time,urllib.request,urllib.error,os,gzip,glob,collections,sys
from concurrent.futures import ThreadPoolExecutor
GAP=int(sys.argv[1]); LIM=float(sys.argv[2]); t0=time.time()
lb={r['agentId']:r for r in json.load(open('lb.json')) if len(r['deckCardIds'])==40}; G=json.load(open('games.json'))
S=json.load(open('seen.json')) if os.path.exists('seen.json') else {}
def seen(d):
    o=[]
    for s,h in(('first','firstHand'),('second','secondHand')):
        c=collections.Counter()
        for f in d['replayFrames']:
            for k,v in collections.Counter(x['cardId'] for x in f[h] or []).items(): c[k]=max(c[k],v)
        o.append(dict(c))
    return o
for p in glob.glob('g/*.gz'):
    k=os.path.basename(p)[:-3]
    if k not in S and k in G: S[k]=seen(json.load(gzip.open(p,'rt')))
an=json.load(open('types.json')); lists=[(collections.Counter(a),t) for a,t in an]
memo={}
def label(k,seat):
    if (k,seat) not in memo:
        c={int(a):b for a,b in S[k][seat].items()}; memo[k,seat]=max((sum(min(v,L[i]) for i,v in c.items())/max(1,sum(c.values())),-n) for n,(L,t) in enumerate(lists)); q=memo[k,seat]; memo[k,seat]=(lists[-q[1]][1],q[0])
    return memo[k,seat][0]
B=collections.defaultdict(list)
for k,g in G.items(): B[g['firstAgentId']].append((g['finishedAt'],k,0)); B[g['secondAgentId']].append((g['finishedAt'],k,1))
B={a:sorted(v) for a,v in B.items() if a in lb and lb[a]['rating']>=1450}
def need():
    q=set()
    for a,v in B.items():
        kn=[i for i,(t,k,s) in enumerate(v) if k in S]
        if not kn or kn[0]>0: q.add(v[0][1])
        if not kn or kn[-1]<len(v)-1: q.add(v[-1][1])
        for i,j in zip(kn,kn[1:]):
            if j-i>1 and (j-i>GAP or label(v[i][1],v[i][2])!=label(v[j][1],v[j][2])): q.add(v[(i+j)//2][1])
    return q
bad=set()
def one(k):
    for i in range(3):
        try:
            r=urllib.request.urlopen(urllib.request.Request(f'https://api.sv-ai-arena.dev/api/games/{k}/spectate',headers={'User-Agent':'python-client','Accept-Encoding':'gzip'}),timeout=40); b=r.read()
            d=json.loads(gzip.decompress(b) if r.headers.get('Content-Encoding')=='gzip' else b); return k,seen(d) if d.get('handsRevealed') else None
        except urllib.error.HTTPError as e:
            if e.code in(403,404,409): return k,None
            time.sleep(3*(i+1))
        except Exception: time.sleep(3*(i+1))
    return k,None
with ThreadPoolExecutor(4) as ex:
    while time.time()-t0<LIM:
        q=sorted(need()-bad)
        print(int(time.time()-t0),'残り',len(q),'既知',len(S),flush=True)
        if not q: print('DONE'); break
        for k,r in ex.map(one,q[:240]):
            if r: S[k]=r
            else: bad.add(k)
json.dump(S,open('seen.json.t','w')); os.replace('seen.json.t','seen.json')
