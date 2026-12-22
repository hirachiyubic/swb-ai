import urllib.error,json,urllib.request,time,os,gzip,collections
from concurrent.futures import ThreadPoolExecutor
B='https://api.sv-ai-arena.dev/api'
def get(u):
    for i in range(3):
        try: return json.load(urllib.request.urlopen(u,timeout=30))
        except urllib.error.HTTPError as e:
            if e.code==409: return None
            time.sleep(3)
        except Exception: time.sleep(2*(i+1))
lb={r['agentId']:r for r in json.load(open('lb.json'))}
G=[]
for g in json.load(open('meta.json')):
    s=0 if g['firstAgentId']==g['_b'] else 1; r=g['firstAgentRating'] if s==0 else g['secondAgentRating']
    if lb[g['_b']]['name']!='はんぺん' and (r or 0)>=1680: G.append((-r,g))
import random; random.Random(1).shuffle(G); G.sort(key=lambda x:-x[0]<1840); print('候補',len(G),flush=True); T=time.time()
def one(x):
    g=x[1]; fn=f"g/{g['gameId']}.gz"
    if os.path.exists(fn) or time.time()-T>560: return 0
    s=get(f"{B}/games/{g['gameId']}/spectate")
    if not s or not s.get('handsRevealed'): return 0
    s['_m']=g; gzip.open(fn+'.t','wt').write(json.dumps(s,ensure_ascii=False)); os.replace(fn+'.t',fn); time.sleep(.2); return 1
with ThreadPoolExecutor(5) as ex: print(sum(ex.map(one,G)))
