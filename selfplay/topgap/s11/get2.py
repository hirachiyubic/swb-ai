import json,urllib.request,urllib.error,time,os,gzip,collections,re
from concurrent.futures import ThreadPoolExecutor
B='https://api.sv-ai-arena.dev/api'
s=open('/home/user/swb-ai/csharp/src/SwbAi.Core/Decks.cs').read(); i=s.find('Nightmare11Revive ='); K=collections.Counter({int(a):int(b) for a,b in re.findall(r'\[(\d+)\] = (\d)',s[i:i+700].split('};')[0])})
def get(u):
    for i in range(4):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'swbai'}),timeout=30))
        except urllib.error.HTTPError as e:
            if e.code in(403,404,409): return None
        except Exception: pass
        time.sleep(2*(i+1))
lb=json.load(open('lb.json'))
ov=lambda r:sum((K&collections.Counter(r['deckCardIds'])).values())
A=[(r['agentId'],r['name']) for r in lb if r['name']=='swbai-nm-11' or (r['deckClass']=='ナイトメア' and r['rating']>=1640 and ov(r)>=33)]
print(A); L={}
for a,n in A:
    for p in range(1,6):
        d=get(f'{B}/agents/{a}/games?page={p}&pageSize=100')
        if not d: break
        for g in d['games']:
            if g['status']=='finished' and g.get('winnerSeat') in(0,1): L.setdefault(g['gameId'],dict(g,_f=[]))['_f'].append(n)
        if p>=d['totalPages']: break
        time.sleep(.2)
json.dump(L,open('index.json','w'),ensure_ascii=False); print(len(L),collections.Counter(n for g in L.values() for n in g['_f']),flush=True)
def one(k):
    fn=f'g/{k}.gz'
    if os.path.exists(fn): return 0
    s=get(f'{B}/games/{k}/spectate')
    if not s or not s.get('handsRevealed'): return 0
    s['_m']=L[k]
    with gzip.open(fn+'.t','wt',compresslevel=4) as f: f.write(json.dumps(s,ensure_ascii=False))
    os.replace(fn+'.t',fn); time.sleep(.2); return 1
with ThreadPoolExecutor(3) as ex: print(sum(ex.map(one,L)))
print('DONE')
