# マリガンだけを変えた直接比べ。同じ種・同じ相手デッキ・同じ操縦（モデル3）。md.py 探索 秒 種
import sys,json,random,time,collections,ctypes as C,multiprocessing as mp,numpy as np
sys.path[:0]=['/home/user/swb-ai/selfplay','/home/user/w']
M='/mnt/project-files/models/bot2_m3_m2_ladderfix2.onnx'; B0='/mnt/project-files/models/ppo_focus_u88114.onnx'; L=None
def job(j):
    global L,mm,W,MO,OP,sd
    v,cfg,seed,deck,cid=j
    if L is None:
        import search_duel as sd, mm; L=sd.load_lib(None); W=np.load('/home/user/w/mull_w.npy'); MO=sd.Model(M,1); OP=sd.Model(B0,1); L.swb_env_eval.restype=C.c_void_p; L.swb_env_eval.argtypes=[C.c_void_p]*3
    ds=[sd.expand(sd.NIGHTMARE),deck]; first=seed&1
    env=L.swb_game_new(sd.ids(ds[0]),5,sd.ids(ds[1]),cid,seed,first); B=[sd.Bot(L,cfg,seed*2+i+1,[MO,OP][i] if AL else None,AL,[cid,5][i],ds[1-i]) for i in (0,1)]; done=0; diff=0
    while True:
        s=L.swb_env_status(env)
        if s>=2: break
        a=None
        if s==0 and not done:
            p=L.swb_env_eval(env,None,None); A=json.loads(C.string_at(p).decode()); L.swb_free_string(p); done=1; d0=A[0]['desc']
            if DBG: print(A[:3],len(A))
            H=hand(A)
            seat=0 if first==0 else 1; t=mm.table_keep(H,cid-1); l=mm.keep(W,H,seat,cid-1); k=t if v=='table' else l; diff=int(t!=l)
            if not diff: L.swb_env_free(env); [x.close() for x in B]; return .5,0,seed&1
            mask=sum(1<<i for i,x in enumerate(k) if not x); base=min(x['action'] for x in A); a=base+mask
        if a is None: a=B[s].act(env)
        if L.swb_env_step(env,a): raise RuntimeError(sd.last_error(L))
    L.swb_env_free(env); [x.close() for x in B]
    return (.5 if s==4 else int(s==2)),diff,seed&1
import os
AL=float(os.environ.get('AL','.5'))
DBG=0
N2I={x['name']:x['card_id'] for x in json.load(open('/home/user/swb-ai/data/swb_bundle.json'))['cards'] if x['card_id'] in __import__('search_duel').NIGHTMARE}
def hand(A):
    b=min(x['action'] for x in A); d={x['action']-b:x['desc']['option']['label'] for x in A}
    return [N2I[d[1<<i].split('：')[1]] for i in range(4)]
if __name__=='__main__':
    cfg,sec,s0=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); lb=[r for r in json.load(open('lb.json')) if r['rating']>=1700 and len(r['deckCardIds'])==40]; CL={'エルフ':1,'ロイヤル':2,'ウィッチ':3,'ドラゴン':4,'ナイトメア':5,'ビショップ':6,'ネメシス':7}
    r=random.Random(s0); J=[]
    for p in range(20000):
        o=r.choice(lb); J+=[(v,cfg,s0*100000+p,o['deckCardIds'],CL[o['deckClass']]) for v in ('table','top')]
    t=time.time(); R=[]
    with mp.get_context('spawn').Pool(int(sys.argv[4])) as P:
        for x in P.imap(job,J):
            R.append(x)
            if time.time()-t>sec: P.terminate(); break
    n=len(R)//2; pr=[(R[2*i],R[2*i+1]) for i in range(n)]; json.dump(pr,open(f'md_{s0}.json','w'))
    for nm,f in (('全部',lambda a:1),('先攻',lambda a:a[2]==0),('後攻',lambda a:a[2]==1)):
        q=[(a,b) for a,b in pr if f(a)]; d=np.array([b[0]-a[0] for a,b in q]); print(nm,len(q),'組 表 %.3f 上位流 %.3f 差 %+.3f±%.3f 残し方が違う組 %d'%(np.mean([a[0] for a,b in q]),np.mean([b[0] for a,b in q]),d.mean(),1.96*d.std()/len(d)**.5,sum(a[1] for a,b in q)),'違う組だけの差 %+.3f±%.3f'%(d[[a[1]==1 for a,b in q]].mean(),1.96*d[[a[1]==1 for a,b in q]].std()/max(1,sum(a[1] for a,b in q))**.5),flush=True)
