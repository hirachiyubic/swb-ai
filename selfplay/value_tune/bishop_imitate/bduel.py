# 候補(デッキ:モデル:alpha)がビショップを持つ。相手はランキングのデッキを元モデルが打つ。同じ種・同じ相手で比べる
import sys,json,random,time,os,collections
sys.path.insert(0,'/home/user/swb-ai/selfplay'); import search_duel as sd
from collections import Counter
sys.path.insert(0,'/home/user/b'); import prior as PR
MD='/home/user/models/'; OPPM='ppo_focus_u88114'
DECKS=json.load(open('/home/user/b/decks.json'))
def cls(d): return int(Counter(str(x)[3] for x in d if str(x)[3]!='0').most_common(1)[0][0])
def job(j):
    (dk,m,al,cfg,mu,pm,pw),ocfg,seed,deck,cid,var=j
    global L,MS
    if 'L' not in globals(): L=sd.load_lib('/home/user/swb-ai/native/bin/linux-x64/libswb_ffi.so'); MS={}; PR.setup(L)
    for p in (m,OPPM):
        if p not in MS: MS[p]=sd.Model(MD+p+'.onnx',1)
    ds=[sorted(DECKS[dk]),deck]; cs=[6,cid]
    env=L.swb_game_new(sd.ids(ds[0]),6,sd.ids(ds[1]),cid,seed,var&1); assert env,sd.last_error(L)
    B=[sd.Bot(L,cfg,seed*2+1,MS[m],al,cid,ds[1]),sd.Bot(L,ocfg,seed*2+2,MS[OPPM],.5,6,ds[0])]
    if mu: 
        T=json.load(open('/home/user/b/'+mu+'.json'))[str(cid)]; k=list(T); import ctypes as C
        assert L.swb_teacher_set_mulligan(C.c_void_p(B[0].t),sd.ids([int(x) for x in k]),(C.c_int*len(k))(*[T[x] for x in k]),len(k))==0
    while True:
        s=L.swb_env_status(env)
        if s>=2: break
        if s==0 and pm: PR.apply(L,B[0].t,env,pm,float(pw))
        if s<0 or L.swb_env_step(env,B[s].act(env)): return None
    L.swb_env_free(env); [x.close() for x in B]
    return int(s==2),cid
if __name__=='__main__':
    import multiprocessing as mp
    sec=float(sys.argv[1]); sd0=int(sys.argv[2]); ocfg=sys.argv[3]; cands=[]
    for c in sys.argv[4:]:
        dk,m,al,cfg,mu,pm,pw=(c.split(':')+['']*3)[:7]; cands.append((dk,m,float(al),cfg,mu,pm,pw))
    lb=json.load(open('/home/user/b/lb.json')); OC=os.environ.get('OPP')
    K=[(cls(r['deckCardIds']),r['deckCardIds']) for r in lb if 1500<=r['rating']<=1850 and r['wins']+r['losses']>=20 and len(r['deckCardIds'])==40]
    if OC: K=[k for k in K if str(k[0])==OC]
    r=random.Random(sd0); J=[]
    for p in range(3000):
        c,d=r.choice(K); J+=[(x,ocfg,sd0*10000+p,sorted(d),c,p&1) for x in cands]
    t=time.time();R=[]; n=len(cands)
    with mp.get_context('spawn').Pool(int(os.environ.get('WK',4))) as P:
        for x in P.imap(job,J):
            R.append(x)
            if time.time()-t>sec: P.terminate(); break
    R=R[:len(R)//n*n]; json.dump([sys.argv[4:],R],open(f'/home/user/b/res_{sd0}_{int(t)}.json','w'))
    print('相手デッキ',len(K),'局',len(R)//n)
    for i,c in enumerate(sys.argv[4:]):
        q=[x for x in R[i::n] if x]; e=[x[0] for x in q if x[1]==1]
        print(c,f'{sum(x[0] for x in q)}/{len(q)} {100*sum(x[0] for x in q)/max(1,len(q)):.1f}% エルフ {sum(e)}/{len(e)}')
