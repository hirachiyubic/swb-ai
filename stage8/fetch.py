import json,urllib.request,time,os,collections,sys
from concurrent.futures import ThreadPoolExecutor
B='https://api.sv-ai-arena.dev/api'
def get(u):
    for i in range(4):
        try: return json.load(urllib.request.urlopen(u,timeout=30))
        except Exception as e: time.sleep(2*(i+1))
lb=[];p=1
while True:
    d=get(f'{B}/leaderboard?page={p}&pageSize=100'); lb+=d['items']
    if p>=d['totalPages']: break
    p+=1
json.dump(lb,open('/tmp/lad/lb.json','w'),ensure_ascii=False)
me=[r for r in lb if r['name']=='swbai-teacher-nm'][0]
def key(r): return collections.Counter({c['cardId']:c.get('count',1) for c in r['deckCards']}) if r.get('deckCards') else collections.Counter()
K=key(me); print('cards',sum(K.values()), 'entry keys',list(me.keys()))
sim=[]
for r in lb:
    o=sum((K&key(r)).values())
    if o>=30: sim.append((r['rating'],o,r['name'],r['agentId'],r.get('gamesPlayed') or r.get('games')))
sim.sort(reverse=True)
for s in sim[:25]: print(s)
json.dump(sim,open('/tmp/lad/sim.json','w'))
print('top overall'); 
for r in sorted(lb,key=lambda r:-r['rating'])[:25]: print(r['rating'],r['deckClass'],r['name'],r.get('wins'),r.get('losses'))
c=collections.defaultdict(list)
for r in lb:
    c[r['deckClass']].append(r['rating'])
print({k:(len(v),sum(x>=1700 for x in v)) for k,v in c.items()})
print([ (r['rating'],r['deckClass'],r['name']) for r in lb if 'swbai' in r['name']])
