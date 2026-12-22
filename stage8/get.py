import json,urllib.request,time,os,gzip
from concurrent.futures import ThreadPoolExecutor
B='https://api.sv-ai-arena.dev/api'; OUT='/tmp/lad/g/'
def get(u):
    for i in range(4):
        try: return json.load(urllib.request.urlopen(u,timeout=30))
        except Exception: time.sleep(2*(i+1))
sim=json.load(open('/tmp/lad/sim.json')); lb=json.load(open('/tmp/lad/lb.json'))
ag=[(s[3],s[2],2) for s in sim if s[0]>=1780 and s[1]>=37][:12]
me=[r['agentId'] for r in lb if r['name'] in('swbai-teacher-nm','swbai-nm-lethal')]
ag=[(m,'us',3) for m in me]+ag
L={}
for a,n,pg in ag:
    for p in range(1,pg+1):
        d=get(f'{B}/agents/{a}/games?page={p}&pageSize=100')
        if not d: break
        for g in d['games']:
            if g['status']=='finished' and g.get('winnerSeat') in(0,1): L.setdefault(g['gameId'],dict(g,_a=a,_n=n))
        if p>=d['totalPages']: break
        time.sleep(.2)
print(len(L),flush=True)
json.dump(L,open('/tmp/lad/index.json','w'))
def one(k):
    fn=OUT+k+'.gz'
    if os.path.exists(fn): return 0
    s=get(f'{B}/games/{k}/spectate')
    if not s or not s.get('handsRevealed'): return 0
    s['_m']=L[k]; gzip.open(fn,'wt').write(json.dumps(s,ensure_ascii=False)); time.sleep(.2); return 1
with ThreadPoolExecutor(3) as ex: print(sum(ex.map(one,list(L))))
print('DONE')
