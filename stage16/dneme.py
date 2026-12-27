"""python duel.py OUT CFG_A CFG_B FIRST_SEED N [maxsec]  cfg = tok|fc:世界/ビーム[,設定]。両者とも相手デッキは既知。1局1行"""
import sys,time,json; import tokm; from tokm import D; import numpy as np
out,ca,cb,s0,n=sys.argv[1:6]; s0=int(s0); n=int(n); lim=float(sys.argv[6]) if len(sys.argv)>6 else 1e9
sys.path.insert(0,'/home/user/w/fast'); import fasttoken as F, ctypes as C
class Fm:
    calls=rows=0; seconds=0.
    def __init__(s,p): s.f=F.Fast(p,1); s.fn=F.LIB.ft_value; s.ctx=s.f.p
lib=D.load_lib(None); M={}; W={'v3':'/home/user/w/fast/token_v3.tkn','mid':'/home/user/w/fast/token_v4mid.tkn','v4':'/home/user/w/fast/token_v4.tkn'}
class Bt(D.Bot):   # .tkn は ctx つきで直接つなぐ
    def __init__(s,lib,cfg,seed,m,al,cl,dk):
        super().__init__(lib,cfg,seed,None if isinstance(m,Fm) else m,al,cl,dk)
        if isinstance(m,Fm) and lib.swb_teacher_set_value_fn(s.t,C.cast(m.fn,C.c_void_p),m.ctx,al): raise RuntimeError(D.last_error(lib))

def model(k):
    if k in W and k not in M: M[k]=Fm(W[k]) #({'v1':'/mnt/project-files/fast_token/fast/token_v1.tkn','v2':'/home/user/w/fast/token_v2.tkn'}[k])
    if k not in M: M[k]=tokm.Tok() if k=='tok' else D.Model('/mnt/project-files/models/train15_50M_20261226.onnx',1)
    return M[k]
dk=json.load(open('/home/user/w/tok/decks15.json'))['decks']
top=[d for d in dk if d['kind']=='ranked' and d['rating']>=1600]
import glob,collections
seen={}; mine=None
for p in sorted(glob.glob('/home/user/w/rv_*/nm*/states/*.jsonl')):
    x=json.loads(open(p).readline()); y=x['battle']; u,z=('first','second') if x['yourSeat']==0 else ('second','first'); d=[c['cardId'] for c in y[z]['initialDeck']]
    e=collections.Counter((c//10000)%10 for c in d); e.pop(0,None); mine=mine or {'card_ids':[c['cardId'] for c in y[u]['initialDeck']],'class_id':5}
    if e.most_common(1)[0][0]==7: seen[p]={'card_ids':d,'class_id':7,'class_name':'ネメシス'}
foes=list(seen.values()); print('ネメシス',len(foes),flush=True)
# 席0はいつも自分のナイトメア。先攻を入れ替え、同じ種で ca の版を順に打つ
t0=time.time()
rng=np.random.default_rng(s0); lim_=lim
while time.time()-t0<lim:
    foe=foes[rng.integers(len(foes))]; first=int(rng.integers(2)); sd=int(rng.integers(1<<40)); d=[mine,foe]
    for c0 in ca.split('+'):
        c=[c0,cb]; env=lib.swb_game_new(D.ids(sorted(mine['card_ids'])),5,D.ids(sorted(foe['card_ids'])),7,sd,first); bots=[]
        for i in(0,1):
            kd,cfg=c[i].split(':'); bots.append(Bt(lib,cfg,sd%100000*2+i+1,model(kd),.5,d[1-i]['class_id'],sorted(d[1-i]['card_ids'])))
        t=time.time(); mv=0
        while mv<600:
            st=lib.swb_env_status(env)
            if st>=2 or st<0: break
            a=bots[st].act(env); mv+=1
            if lib.swb_env_step(env,a): raise RuntimeError(D.last_error(lib))
        w={2:1,3:0}.get(st); open(out,'a').write(json.dumps([c0,sd,first,w,round(time.time()-t,1)])+'\n')
        for b in bots: b.close()
        lib.swb_env_free(env)
