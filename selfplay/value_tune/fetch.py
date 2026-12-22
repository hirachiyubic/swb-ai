# 自分の2体のランクマのリプレイを全部取る（公開API、キー不要の経路）
import json,gzip,os,time,sys,urllib.request
from concurrent.futures import ThreadPoolExecutor
B='https://api.sv-ai-arena.dev/api'; OUT='/home/user/loop/games'
def get(u,h={}):
    for i in range(4):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(u,headers=h),timeout=30))
        except Exception as e: err=e; time.sleep(2*(i+1))
    print('fail',u,err); return None
ag=get(f'{B}/agent/user-key',{'X-Api-Key':os.environ['SVA_USER_KEY']})
decks={}
todo=[]
for a in ag:
    if a['agentIndex'] not in (4,5): continue
    aid=a.get('id') or a.get('agentId'); page=1
    while True:
        d=get(f'{B}/agents/{aid}/games?page={page}&pageSize=100')
        if not d: break
        for g in d['games']:
            fn=f"{OUT}/{g['gameId']}.json.gz"
            if g['status']=='finished' and not os.path.exists(fn): todo.append((g,a['agentIndex'],aid,fn))
        if page>=d['totalPages']: break
        page+=1
def one(t):
    g,ix,aid,fn=t
    s=get(f"{B}/games/{g['gameId']}/spectate")
    if not s or not s.get('handsRevealed'): return 0
    s['_meta']={k:g.get(k) for k in ('firstAgentId','secondAgentId','firstAgentName','secondAgentName','winnerSeat','startedAt','finishedAt','createdAt')}
    s['_us']=0 if g['firstAgentId']==aid else 1; s['_bot']=ix
    with gzip.open(fn+'.tmp','wt') as f: json.dump(s,f,ensure_ascii=False)
    os.replace(fn+'.tmp',fn); time.sleep(0.3); return 1
with ThreadPoolExecutor(2) as ex: n=sum(ex.map(one,todo))
print('new',n,'total',len(os.listdir(OUT)))
