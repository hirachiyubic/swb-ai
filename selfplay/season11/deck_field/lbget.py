import json,urllib.request,time,collections,datetime
B='https://api.sv-ai-arena.dev/api'
def get(u):
    for i in range(4):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'swbai'}),timeout=30))
        except Exception as e: err=e; time.sleep(2*(i+1))
    raise err
lb=[];p=1
while True:
    d=get(f'{B}/leaderboard?page={p}&pageSize=100'); lb+=d['items']
    if p>=d['totalPages']: break
    p+=1
json.dump(lb,open('lb.json','w'),ensure_ascii=False)
print(len(lb),{k:v for k,v in lb[0].items() if k!='deckCardIds'})
D=json.load(open('decks14.json'))['decks']
known=[collections.Counter(d['card_ids']) for d in D if d['kind']!='variant']
seen=set()
print('classes all',collections.Counter(r['deckClass'] for r in lb)); print('1300-1800',collections.Counter(r['deckClass'] for r in lb if 1300<=r['rating']<=1800))
for r in sorted(lb,key=lambda r:-r['rating'])[:60]:
    c=collections.Counter(r['deckCardIds']); ov=max(sum((c&k).values()) for k in known)
    print(r['rating'],r['deckClass'],r['name'][:34],r.get('wins'),r.get('losses'),'近い既知',ov)
