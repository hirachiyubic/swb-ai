import json,urllib.request,time,os,gzip,collections,sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'/home/user/swb-ai/selfplay'); import search_duel as D
B='https://api.sv-ai-arena.dev/api'; K=collections.Counter(D.NIGHTMARE)
def get(u):
    for i in range(4):
        try: return json.load(urllib.request.urlopen(u,timeout=30))
        except Exception: time.sleep(2*(i+1))
lb=json.load(open('lb.json'))
A=[(r['agentId'],r['name']) for r in lb if r['name'] in('swbai-nm-lethal','swbai-teacher-nm')]
A+=[(r['agentId'],r['name']) for r in lb if r['deckClass']=='ナイトメア' and r['rating']>=1900 and sum((K&collections.Counter(r['deckCardIds'])).values())>=38]
print(A)
L={}
for a,n in A:
    p=1
    while p<=4:
        d=get(f'{B}/agents/{a}/games?page={p}&pageSize=100')
        if not d: break
        for g in d['games']:
            if g['status']=='finished' and g.get('winnerSeat') in(0,1): L.setdefault(g['gameId'],dict(g,_f=[]))['_f'].append(n)
        if p>=d['totalPages']: break
        p+=1; time.sleep(.2)
json.dump(L,open('index.json','w'),ensure_ascii=False); print(len(L),flush=True)
def one(k):
    fn=f'g/{k}.gz'
    if os.path.exists(fn): return 0
    s=get(f'{B}/games/{k}/spectate')
    if not s or not s.get('handsRevealed'): return 0
    s['_m']=L[k]
    with gzip.open(fn+'.t','wt',compresslevel=4) as f: f.write(json.dumps(s,ensure_ascii=False))
    os.replace(fn+'.t',fn); time.sleep(.2); return 1
O=sorted(L,key=lambda k:('swbai' in L[k]['_f'][0], -len(L[k]['_f'])))
with ThreadPoolExecutor(3) as ex: print(sum(ex.map(one,O)))
print('DONE')
