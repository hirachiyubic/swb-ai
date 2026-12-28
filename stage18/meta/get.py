import json,time,urllib.request,urllib.error,os
from concurrent.futures import ThreadPoolExecutor
B='https://api.sv-ai-arena.dev/api'
def get(u):
    for i in range(4):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'python-client'}),timeout=30))
        except urllib.error.HTTPError as e:
            if e.code in(403,404,409): return None
        except Exception: pass
        time.sleep(2*(i+1))
lb=[];p=1
while True:
    d=get(f'{B}/leaderboard?page={p}&pageSize=100'); lb+=d['items']
    if p>=d['totalPages']: break
    p+=1
json.dump(lb,open('lb.json','w'),ensure_ascii=False)
G={}
def ag(r):
    out=[];p=1
    while p<=8:
        d=get(f"{B}/agents/{r['agentId']}/games?status=finished&page={p}&pageSize=100")
        if not d: break
        out+=[g for g in d['games'] if g.get('season')==11 and g.get('winnerSeat') in (0,1) and g['isRated'] and not g['isAborted']]
        if p>=d['totalPages']: break
        p+=1; time.sleep(.15)
    return out
A=[r for r in lb if r['rating']>=1450 and r['wins']+r['losses']>=5]
print(len(lb),len(A),flush=True)
with ThreadPoolExecutor(3) as ex:
    for o in ex.map(ag,A):
        for g in o: G[g['gameId']]=g
json.dump(G,open('games.json','w')); print(len(G))
