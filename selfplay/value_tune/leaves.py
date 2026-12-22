# 探索が実際に採点している葉の局面を集める（1回の問い合わせから最大16局面を1組）
import sys,json,random,time,collections,numpy as np
sys.path.insert(0,'/home/user/swb-ai/selfplay'); import search_duel as sd
def run(a):
    seed,sec,model=a; L=sd.load_lib('/home/user/swb-ai/native/bin/linux-x64/libswb_ffi.so'); L.swb_load_bundle(str(sd.ROOT/'data/swb_bundle.json').encode())
    m=sd.Model(model,1); r=np.random.RandomState(seed); G=[]; import ctypes as CT; f0=m.fn
    def cb(c,o,n,out):
        if n>=16 and r.rand()<.25: x=np.ctypeslib.as_array(o,shape=(n,1792)); G.append(x[r.choice(n,16,False)].copy())
        return f0(c,o,n,out)
    m.fn=sd.VALFN(cb); C=json.load(open('/home/user/loop/agent_decks.json')); R=random.Random(seed); K=sorted(k for k in C if len(C[k])==40); t=time.time()
    while time.time()-t<sec:
        d=C[R.choice(K)]; cid=int(collections.Counter(str(x)[3] for x in d if str(x)[3]!='0').most_common(1)[0][0]); ds=[sd.expand(sd.NIGHTMARE),d]; cs=[5,cid]
        s0=R.randrange(10**6); env=L.swb_game_new(sd.ids(ds[0]),5,sd.ids(d),cid,s0,s0&1); B=[sd.Bot(L,'2/8',s0+i,m,.5,cs[1-i],ds[1-i]) for i in (0,1)]
        while L.swb_env_status(env)<2 and time.time()-t<sec: L.swb_env_step(env,B[L.swb_env_status(env)].act(env))
        L.swb_env_free(env); [b.close() for b in B]
    return np.stack(G)
if __name__=='__main__':
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(4) as P: o=np.concatenate(P.map(run,[(100+i,float(sys.argv[1]),'/home/user/models/ppo_focus_u88114.onnx') for i in range(4)]))
    np.save('/home/user/loop/leaves.npy',o); print(o.shape)
