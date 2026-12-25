import json,urllib.request,time,collections,re
B='https://api.sv-ai-arena.dev/api'
def get(u):
    for i in range(4):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'swbai'}),timeout=30))
        except Exception: time.sleep(2*(i+1))
lb=[];p=1
while True:
    d=get(f'{B}/leaderboard?page={p}&pageSize=100'); lb+=d['items']
    if p>=d['totalPages']: break
    p+=1
json.dump(lb,open('lb.json','w'),ensure_ascii=False)
s=open('/home/user/swb-ai/csharp/src/SwbAi.Core/Decks.cs').read(); i=s.find('Nightmare11Revive ='); K=collections.Counter({int(a):int(b) for a,b in re.findall(r'\[(\d+)\] = (\d)',s[i:i+700].split('};')[0])}); print(sum(K.values()))
print(len(lb)); n=0
for r in sorted(lb,key=lambda r:-r['rating']):
    if r['deckClass']=='ナイトメア' and n<35:
        n+=1; print(r['rating'],sum((K&collections.Counter(r['deckCardIds'])).values()),r['name'],r.get('wins'),r.get('losses'))
