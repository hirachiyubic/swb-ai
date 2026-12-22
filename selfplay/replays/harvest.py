import json,urllib.request,time,gzip,os,sys
B='https://api.sv-ai-arena.dev/api'; OUT='/tmp/harv/games'; os.makedirs(OUT,exist_ok=True)
def get(u):
    for i in range(4):
        try: return json.load(urllib.request.urlopen(u,timeout=30))
        except Exception as e: time.sleep(2*(i+1))
    return None
top=json.load(open('/tmp/harv/top30.json'))[int(sys.argv[2]):int(sys.argv[1]):2]
decks={}
if os.path.exists('/tmp/harv/decks_'+sys.argv[2]+'.json'): decks=json.load(open('/tmp/harv/decks_'+sys.argv[2]+'.json'))
n=0
for rank,name,cls,rating,total,aid in top:
    page=1
    while True:
        d=get(f'{B}/agents/{aid}/games?page={page}&pageSize=100')
        if not d: break
        decks[aid]=d['agent']['deckCardIds']
        for g in d['games']:
            if g['status']!='finished': continue
            fn=f"{OUT}/{g['gameId']}.json.gz"
            if os.path.exists(fn): continue
            s=get(f"{B}/games/{g['gameId']}/spectate")
            if not s or not s.get('handsRevealed'): continue
            s['_meta']={k:g.get(k) for k in ('firstAgentId','secondAgentId','firstAgentName','secondAgentName','firstAgentRating','secondAgentRating','winnerSeat')}
            with gzip.open(fn,'wt') as f: json.dump(s,f,ensure_ascii=False)
            n+=1; time.sleep(0.3)
        if page>=d['totalPages']: break
        page+=1
    json.dump(decks,open('/tmp/harv/decks_'+sys.argv[2]+'.json','w'))
    print(rank,name,'done, new',n,flush=True)
