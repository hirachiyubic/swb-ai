# 後攻のナイトメアで、設定どうしを同じ種・同じ相手で比べる（エクストラPPを最初に使った手番も数える）： xduel.py 秒 種 設定A 設定B …
import sys,json,random,time,os,collections,ctypes as C,multiprocessing as mp
sys.path.insert(0,'/home/user/swb-ai/selfplay'); import search_duel as sd
M=os.environ.get('MODEL','/home/user/models/ppo_focus_u88114.onnx'); LIB=os.environ.get('LIB','/home/user/swb-ai/native/swb_ffi/target/release/libswb_ffi.so'); SEAT=int(os.environ.get('SEAT','1')); ALT=os.environ.get('ALT')
# デッキの替え：設定の後ろに @-カード番号+カード番号…
import re
def VAR(dv):
    c=collections.Counter(sd.expand(sd.NIGHTMARE))
    for g,i in re.findall(r'([-+])(\d{8})',dv or ''): c[int(i)]+=1 if g=='+' else -1
    d=[k for k in sorted(c) for _ in range(c[k])]; assert len(d)==40 and min(c.values())>=0; return d
MS={}
def job(j):
    cfg,opp,seed,deck,cid=j; mn=None
    if '~' in cfg: cfg,mn=cfg.split('~')  # 設定の後ろに ~m4 で、こちら側だけ別のモデル
    dv=None
    if '@' in cfg: cfg,dv=cfg.split('@')
    global L,MO
    if 'L' not in globals():
        L=sd.load_lib(LIB); L.swb_load_bundle(str(sd.ROOT/'data/swb_bundle.json').encode()); MO=None if M=='none' else sd.Model(M,1)
        L.swb_env_eval.argtypes=[C.c_void_p,C.c_void_p,C.c_void_p]; L.swb_env_eval.restype=C.c_void_p
    if mn and mn not in MS: MS[mn]=sd.Model(f'/home/user/models/{mn}.onnx',1)
    ds=[VAR(dv),deck]; env=L.swb_game_new(sd.ids(ds[0]),5,sd.ids(ds[1]),cid,seed,(seed&1) if ALT else SEAT); assert env,sd.last_error(L)
    B=[sd.Bot(L,cfg if i==0 else opp,seed*2+i+1,MS[mn] if mn and i==0 else MO,.5,[cid,5][i],ds[1-i]) for i in (0,1)]; ex=99
    while True:
        s=L.swb_env_status(env)
        if s>=2: break
        a=B[s].act(env)
        if s==0 and not ALT and SEAT==1:
            t=L.swb_env_turn(env)
            if t<=(10 if ex!=99 else 14):  # 予約だけして使わなかった分は戻るので、5ターン目までは最後の1回を数える
                p=L.swb_env_eval(env,None,None)
                if p:
                    q=C.cast(p,C.c_char_p).value.decode(); L.swb_free_string(p)
                    for x in json.loads(q):
                        if x['action']==a and 'extra_pp' in json.dumps(x): ex=(t+1)//2
        if L.swb_env_step(env,a): raise RuntimeError(sd.last_error(L))
    L.swb_env_free(env); [x.close() for x in B]
    return (.5 if s==4 else int(s==2)),ex
if __name__=='__main__':
    sec=float(sys.argv[1]); sd0=int(sys.argv[2]); cs=sys.argv[3:]; OPP=os.environ.get('OPPCFG',cs[0])
    D=json.load(open('/home/user/loop/agent_decks.json')); r=random.Random(sd0); OC=os.environ.get('OPPCLS'); K=sorted(k for k in D if len(D[k])==40 and (not OC or collections.Counter(str(x)[3] for x in D[k] if str(x)[3]!='0').most_common(1)[0][0]==OC)); J=[]
    for p in range(3000):
        d=D[r.choice(K)]; cid=int(collections.Counter(str(x)[3] for x in d if str(x)[3]!='0').most_common(1)[0][0]); J+=[(c,OPP,sd0*10000+p,d,cid) for c in cs]
    t=time.time(); R=[]
    with mp.get_context('spawn').Pool(int(os.environ.get('WK','3'))) as P:
        for x in P.imap(job,J):
            R.append(x)
            if time.time()-t>sec: P.terminate(); break
    n=len(R)//len(cs); json.dump([cs,R[:n*len(cs)]],open(f'/home/user/loop/xd_{sd0}_{'A' if ALT else SEAT}.json','w'))
    for i,c in enumerate(cs):
        q=R[i:n*len(cs):len(cs)]; print(c,f'{sum(x[0] for x in q):.0f}/{n}','EXPP手番',dict(sorted(collections.Counter(x[1] for x in q).items())),flush=True)
