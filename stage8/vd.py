# 公開対局の各手番から局面を抜き出し (obs, 勝敗, 対局id, ...) を作る
import sys,os,json,gzip,glob,types,random,ctypes as C,multiprocessing as mp,time
sys.modules['swb_core']=types.SimpleNamespace(load_bundle=lambda *a:None)
os.environ['SWBAI_BIN']='/home/user/swb-ai/csharp/src/SwbAi.Cli/bin/Release/net8.0/swbai'
sys.path[:0]=['/tmp/lad/tools','/home/user/swb-ai/selfplay']
import numpy as np
lb={r['agentId']:r for r in json.load(open('/tmp/lad/lb.json'))}
def work(paths):
    import replay2data as R, search_duel as D
    L=D.load_lib('/tmp/lad/lib_hold.so'); L.swb_env_open.restype=C.c_void_p; L.swb_env_open.argtypes=[C.c_char_p]; L.swb_env_eval.restype=C.c_void_p; L.swb_env_eval.argtypes=[C.c_void_p]*3
    na=L.swb_action_size(); sp=R.Spec(); X=[];Y=[]; err=0
    for p in paths:
        rng=random.Random(p); d=json.loads(gzip.open(p,'rt').read()); m=d['_m']; ids=[m['firstAgentId'],m['secondAgentId']]
        if ids[0] not in lb or ids[1] not in lb: continue
        dk=[lb[i]['deckCardIds'] for i in ids]; mv=[l for l in d['logs'] if l['actionType'] in('move','end_turn')]
        T={}
        for l in mv: T.setdefault((l['seat'],d['replayFrames'][l['seq']]['turnCount']),[]).append(l)
        pick=[rng.choice(v) if rng.random()<.5 else v[0] for v in T.values()]
        for l in rng.sample(pick,min(12,len(pick))):
            seat=l['seat']
            try:
                cv=R.convert_frame(d,l['seq'],seat,dk)
                for q in (0,1):
                    P=cv['battle'][('first','second')[q]]
                    for z in d['logs']:
                        if z['seq']<l['seq'] and z['seat']==q and 'エクストラPP' in z['description']:
                            zt=d['replayFrames'][z['seq']][('first','second')[q]]['turnCount']; P['extraPpEarlyUsed' if zt<=5 else 'extraPpLateUsed']=True
                s=sp.build(cv)
                if not s.startswith('{'): err+=1; continue
                e=L.swb_env_open(s.encode())
                if not e: err+=1; continue
                o=np.zeros(D.OBS,np.uint8); mk=np.zeros(na,np.uint8); q=L.swb_env_eval(e,o.ctypes.data,mk.ctypes.data); L.swb_free_string(q); L.swb_env_free(e)
            except Exception as ex: err+=1; continue
            X.append(o); own=lb[ids[seat]]; Y.append((m['winnerSeat']==seat,int(d['gameId'][:8],16),d['replayFrames'][l['seq']]['turnCount'],int(own['deckClass']=='ナイトメア'),int(lb[ids[1-seat]]['deckClass']=='ナイトメア')))
    return X,Y,err
if __name__=='__main__':
    fs=sorted(glob.glob('/tmp/lad/g/*.gz')); random.Random(1).shuffle(fs); fs=fs[:int(sys.argv[1])]; t=time.time()
    with mp.get_context('spawn').Pool(3) as P: r=P.map(work,[fs[i::int(sys.argv[2])] for i in range(int(sys.argv[2]))],1)
    X=np.array([x for a in r for x in a[0]],np.uint8); Y=np.array([y for a in r for y in a[1]],np.int64); np.savez_compressed('/tmp/lad/vd.npz',X=X,Y=Y); print(X.shape,X.max(),'err',sum(a[2] for a in r),time.time()-t)
