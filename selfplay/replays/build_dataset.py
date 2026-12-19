# 集めたリプレイ → 学習データ（obs uint8[N,1792]、action、勝敗、手番側のレート）
import json,gzip,glob,os,sys,time,urllib.request,multiprocessing as mp
import numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
DECKS='/tmp/harv/decks_0.json'
def deck(aid, cache):
    if aid in cache: return cache[aid]
    for i in range(3):
        try:
            d=json.load(urllib.request.urlopen(f'https://api.sv-ai-arena.dev/api/agents/{aid}/games?pageSize=1',timeout=30))
            cache[aid]=d['agent']['deckCardIds']; return cache[aid]
        except Exception: time.sleep(2)
    return None
def work(paths):
    import replay2data as R
    cache=json.load(open(DECKS)) if os.path.exists(DECKS) else {}; sp=R.Spec(); out=[]; stats={'ok':0,'nomatch':0,'build_fail':0,'games':0,'skip':0}
    for p in paths:
        try:
            d=json.load(gzip.open(p,'rt')); m=d['_meta']
            dk=[deck(m['firstAgentId'],cache), deck(m['secondAgentId'],cache)]
            if None in dk or len(dk[0])!=40 or len(dk[1])!=40: stats['skip']+=1; continue
            tmp='/tmp/harv/_w%d.json'%os.getpid(); json.dump(d,open(tmp,'w'),ensure_ascii=False)
            st,rows=R.run(tmp, dk, sp=sp)
            for k,v in st.items(): stats[k]+=v
            stats['games']+=1
            w=m['winnerSeat']; rt=[m['firstAgentRating'] or 0, m['secondAgentRating'] or 0]
            for obs,a,seat,mk in rows: out.append((obs,a,seat,1 if w==seat else (-1 if w in (0,1) else 0),rt[seat],mk))
        except Exception as e:
            stats['skip']+=1
    return out,stats
if __name__=='__main__':
    files=sorted(glob.glob('/tmp/harv/games/*.json.gz'))
    done=set()
    if os.path.exists('/tmp/harv/converted.txt'): done=set(open('/tmp/harv/converted.txt').read().split())
    files=[f for f in files if f not in done][:int(sys.argv[1])]
    chunks=[files[i::3] for i in range(3)]
    with mp.Pool(3) as pool: res=pool.map(work,chunks)
    rows=[r for o,_ in res for r in o]; tot={}
    for _,s in res:
        for k,v in s.items(): tot[k]=tot.get(k,0)+v
    if rows:
        os.makedirs('/tmp/harv/data',exist_ok=True)
        n=len(glob.glob('/tmp/harv/data/shard_*.npz'))
        np.savez_compressed(f'/tmp/harv/data/shard_{n:05d}.npz',mask=np.frombuffer(b''.join(r[5] for r in rows),np.uint8).reshape(-1,112),obs=np.frombuffer(b''.join(r[0] for r in rows),np.uint8).reshape(-1,1792),
            action=np.array([r[1] for r in rows],np.int16),seat=np.array([r[2] for r in rows],np.int8),
            outcome=np.array([r[3] for r in rows],np.int8),rating=np.array([r[4] for r in rows],np.int16))
    open('/tmp/harv/converted.txt','a').write(''.join(f+'\n' for f in files))
    print(tot, 'rows', len(rows))
