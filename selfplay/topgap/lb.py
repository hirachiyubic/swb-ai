import json,urllib.request,time,collections,sys
sys.path.insert(0,'/home/user/swb-ai/selfplay'); import search_duel as D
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
json.dump(lb,open('lb.json','w'),ensure_ascii=False)
K=collections.Counter(D.NIGHTMARE)
print(len(lb),[k for k in lb[0] if k not in('deckCards','deckCardIds')])
for r in sorted(lb,key=lambda r:-r['rating'])[:20]: print(r['rating'],r['deckClass'],r['name'],r.get('wins'),r.get('losses'),r.get('gamesPlayed'))
print('--- NM')
n=0
for r in sorted(lb,key=lambda r:-r['rating']):
    o=sum((K&collections.Counter(r['deckCardIds'])).values())
    if r['deckClass']=='ナイトメア' and n<30: n+=1; print(r['rating'],o,r['name'],r['ownerName'],r.get('wins'),r.get('losses'))
    if 'swbai' in r['name']: print('US',r['rating'],r['deckClass'],o,r['name'],r['agentId'],r.get('wins'),r.get('losses'))
