# 対戦相手として当たったナイトメアの公開リプレイを集める（2並列・間隔あり）
import json,gzip,os,time,sys,urllib.request,collections,random
from concurrent.futures import ThreadPoolExecutor
B='https://api.sv-ai-arena.dev/api'; OUT='/home/user/loopb/pub'; T0=time.time(); LIM=float(sys.argv[1])
def get(u):
    for i in range(3):
        try: return json.load(urllib.request.urlopen(u,timeout=30))
        except Exception: time.sleep(2*(i+1))
C=json.load(open('/home/user/loopb/agent_decks.json'))
NM=[a for a,d in C.items() if collections.Counter(str(x)[3] for x in d if str(x)[3]!='0').most_common(1)[0][0]=='6']
PG=int(sys.argv[2]) if len(sys.argv)>2 else 1; idx=f'/home/user/loopb/pub_index{PG}.json'
if os.path.exists(idx): L=json.load(open(idx))
else:
    L={}
    def pg(a):
        d=get(f'{B}/agents/{a}/games?page={PG}&pageSize=100'); time.sleep(.3)
        return a,(d or {}).get('games',[])
    with ThreadPoolExecutor(2) as ex:
        for a,gs in ex.map(pg,NM):
            for g in gs:
                r=g.get('firstAgentRating' if g['firstAgentId']==a else 'secondAgentRating') or 0
                if g['status']=='finished' and g.get('winnerSeat') in (0,1) and r>=1550: L[g['gameId']]=dict(g,_nm=a)
    json.dump(L,open(idx,'w'))
print('nightmare agents',len(NM),'候補',len(L),flush=True)
own=set(os.listdir('/home/user/loopb/games')); K=sorted(k for k in L if k+'.json.gz' not in own and not os.path.exists(f'{OUT}/{k}.json.gz')); random.Random(0).shuffle(K)
def one(k):
    if time.time()-T0>LIM: return 0
    g=L[k]; s=get(f'{B}/games/{k}/spectate')
    if not s or not s.get('handsRevealed'): return 0
    s['_meta']={q:g.get(q) for q in ('firstAgentId','secondAgentId','winnerSeat','finishedAt')}; s['_us']=0 if g['firstAgentId']==g['_nm'] else 1; s['_bot']=0
    with gzip.open(f'{OUT}/{k}.tmp','wt') as f: json.dump(s,f,ensure_ascii=False)
    os.replace(f'{OUT}/{k}.tmp',f'{OUT}/{k}.json.gz'); time.sleep(.3); return 1
with ThreadPoolExecutor(2) as ex: print('new',sum(ex.map(one,K)),'total',len(os.listdir(OUT)))
