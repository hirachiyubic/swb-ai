import sys,json,random,collections,ctypes as C,multiprocessing as mp
sys.path.insert(0,'/home/user/swb-ai/selfplay'); import search_duel as sd
CAT=10752110;TWO={10751120,10951120,11054120};COL=10952110
def job(j):
    plan,seed,deck,cid=j; global L,MO
    if 'L' not in globals():
        L=sd.load_lib('/home/user/swb-ai/native/bin/linux-x64/libswb_ffi.so'); L.swb_load_bundle(str(sd.ROOT/'data/swb_bundle.json').encode()); MO=sd.Model('/home/user/models/m3.onnx',1)
        L.swb_env_view.argtypes=[C.c_void_p,C.c_int64,C.c_uint64]; L.swb_env_view.restype=C.c_void_p
    ds=[sd.expand(sd.NIGHTMARE),deck]; env=L.swb_game_new(sd.ids(ds[0]),5,sd.ids(ds[1]),cid,seed,1)
    B=[sd.Bot(L,'2/8,second_plan=%d'%plan if i==0 else '2/8',seed*2+i+1,MO,.5,[cid,5][i],ds[1-i]) for i in (0,1)]; T={}
    while (s:=L.swb_env_status(env))<2:
        if s==0:
            p=L.swb_env_view(env,0,1); v=json.loads(C.cast(p,C.c_char_p).value); L.swb_free_string(p); m=v['me']
            t=m['turns_started']
            if t>4: break
            T.setdefault(t,[m['hand'],0,0])[2]=m.get('extra_pp_uses') or 0
            if len(T[t])==3: T[t].append(T[t][2])
        L.swb_env_step(env,B[s].act(env))
    L.swb_env_free(env); [b.close() for b in B]
    return plan,T
if __name__=='__main__':
    D=json.load(open('/home/user/loop/agent_decks.json')); r=random.Random(3); K=sorted(k for k in D if len(D[k])==40); J=[]
    for p in range(60):
        d=D[r.choice(K)]; cid=int(collections.Counter(str(x)[3] for x in d if str(x)[3]!='0').most_common(1)[0][0]); J+=[(q,900+p,d,cid) for q in (0,1,2)]
    c=collections.defaultdict(lambda:[0,0])
    with mp.get_context('spawn').Pool(4) as P:
        for plan,T in P.imap_unordered(job,J):
            for t in (1,2,3):
                if t in T and t+1 in T and T[t][3]==0:   # まだ使っていない手番で、その手番に使ったか
                    h=T[t][0]; two=sum(x in TWO for x in h); ok=two>=1 and two+h.count(COL)>=2
                    k=(plan,t,'2コスそろい' if ok else 'そろわず') if t==1 else (plan,t,'')
                    u=T[t+1][3]>0
                    c[k][0]+=u; c[k][1]+=1; k=(plan,t,'猫あり' if CAT in h else '猫なし'); c[k][0]+=u; c[k][1]+=1
    for k in sorted(c): print(k,'%d/%d'%tuple(c[k]))
