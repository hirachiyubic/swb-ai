# モデルどうしの直接対決。席・先後・デッキの持ち主を入れ替えた4局1組、相手デッキは実際にランクマで当たったデッキから
import sys,json,random,time,os,collections
sys.path.insert(0,'/home/user/swb-ai/selfplay'); import search_duel as sd
def job(j):
    a,b,cfg,seed,deck,cid,var=j
    global L,MS
    if 'L' not in globals(): L=sd.load_lib('/home/user/swb-ai/native/bin/linux-x64/libswb_ffi.so'); L.swb_load_bundle(str(sd.ROOT/'data/swb_bundle.json').encode()); MS={}
    for p in (a,b):
        if p not in MS: MS[p]=sd.Model(p,1)
    first=var&1; aseat=var>>1&1; ds=[sd.expand(sd.NIGHTMARE),deck]; cs=[5,cid]
    env=L.swb_game_new(sd.ids(ds[0]),cs[0],sd.ids(ds[1]),cs[1],seed,first); assert env,sd.last_error(L)
    ca,cb=(cfg.split('|')*2)[:2]; B=[sd.Bot(L,ca if i==aseat else cb,seed*2+i+1,MS[a if i==aseat else b],.5,cs[1-i],ds[1-i]) for i in (0,1)]
    while True:
        s=L.swb_env_status(env)
        if s>=2: break
        if L.swb_env_step(env,B[s].act(env)): raise RuntimeError(sd.last_error(L))
    L.swb_env_free(env); [x.close() for x in B]
    return (None if s==4 else int(s-2==aseat)),aseat,cid
if __name__=='__main__':
    import multiprocessing as mp
    a,b,cfg,pairs,sec,wk=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),float(sys.argv[5]),int(sys.argv[6]); sd0=int(sys.argv[7]) if len(sys.argv)>7 else 1
    C=json.load(open('/home/user/loop/agent_decks.json')); r=random.Random(sd0); keys=sorted(k for k in C if len(C[k])==40); J=[]
    for p in range(pairs):
        d=C[r.choice(keys)]; cid=int(collections.Counter(str(x)[3] for x in d if str(x)[3]!='0').most_common(1)[0][0])
        J+=[(a,b,cfg,sd0*10000+p,d,cid,v) for v in range(4)]
    t=time.time(); R=[]
    with mp.get_context('spawn').Pool(wk) as P:
        for x in P.imap(job,J):
            R.append(x)
            if time.time()-t>sec: P.terminate(); break
    R=R[:len(R)//4*4]; w=[x for x in R if x[0] is not None]; n=len(w); k=sum(x[0] for x in w)
    nm=[x for x in w if x[1]==0]
    print(f"{os.path.basename(a)} 対 {os.path.basename(b)} {cfg}: {k}勝{n-k}敗 {100*k/n:.1f}% ±{50/n**.5:.1f} | ナイトメア側 {sum(x[0] for x in nm)}/{len(nm)} 相手デッキ側 {k-sum(x[0] for x in nm)}/{n-len(nm)} {time.time()-t:.0f}秒",flush=True)
