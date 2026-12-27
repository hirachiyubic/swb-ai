import sys,json,time,os,ctypes as C
R=os.path.abspath(os.path.join(os.path.dirname(__file__),'../..')); sys.path[:0]=[R+'/native/fasttoken',R+'/selfplay']
import numpy as np, search_duel as D
from fasttoken import Fast,LIB
X=os.environ.get('X',os.path.expanduser('~/x/')); lib=D.load_lib(os.environ.get('FFI',R+'/native/bin/linux-x64/libswb_ffi.so'))
lib.swb_teacher_last_q.argtypes=[C.c_void_p,C.c_void_p,C.c_void_p,C.c_int]
lib.swb_env_view.restype=C.c_void_p; lib.swb_env_view.argtypes=[C.c_void_p,C.c_int64,C.c_uint64]
lib.swb_teacher_set_policy_fn.argtypes=[C.c_void_p,C.c_void_p,C.c_void_p]
lib.swb_teacher_set_mulligan.argtypes=[C.c_void_p,C.c_void_p,C.c_void_p,C.c_int]
BASE=',node_cap=80000,lethal_nodes=20000,lethal_worlds=8,lethal_ms=30000'
M={}
def model(n):
    if n not in M: M[n]=Fast(f'{X}token_{n}.tkn',1)
    return M[n]
L=[10052110,10651120,10751120,10752110,10753310,10754110,10854120,10951120,10952110,10954110,11002110,11054120]
def T(*a): return dict(zip(L,a))
BYCLS={1:T(1,1,0,1,1,0,0,1,1,0,1,0),2:T(1,1,1,1,0,1,0,1,2,0,1,2),3:T(1,1,1,1,2,1,0,1,2,0,1,2),4:T(1,1,0,1,1,1,0,1,2,0,1,2),5:T(1,1,1,1,0,1,0,1,2,0,1,1),6:T(2,1,1,1,1,0,1,1,1,0,1,2),7:T(1,1,0,1,1,1,0,1,1,1,1,2)}
FIRST={2:T(1,0,1,1,1,0,0,2,1,0,1,2),6:T(2,0,1,1,2,0,0,2,0,0,1,2)}
NM={10052110:3,10751120:3,10752110:3,10753310:3,10754110:3,10754120:3,10854110:1,10854120:1,10951120:3,10952110:3,10954110:3,10954120:3,11002110:3,11054110:2,11054120:3}
class Bot(D.Bot):
    """cfg = v1|v2:世界/ビーム[,設定][,alpha=]"""
    def __init__(s,cfg,seed,mine,opp,first):
        kd,cfg=cfg.split(':'); al=.5; ps=[]
        for p in cfg.split(',')[1:]:
            if p.startswith('alpha='): al=float(p[6:])
            else: ps.append(p)
        cfg=','.join([cfg.split(',')[0]]+ps); m=model(kd)
        super().__init__(lib,cfg.split(',')[0]+BASE+''.join(','+p for p in ps),seed,None,al,opp['class_id'],sorted(opp['card_ids']))
        if lib.swb_teacher_set_value_fn(s.t,C.cast(LIB.ft_value,C.c_void_p),m.p,al): raise RuntimeError(D.last_error(lib))
        if lib.swb_teacher_set_policy_fn(s.t,C.cast(LIB.ft_policy,C.c_void_p),m.p) if kd!='v1' else 0: raise RuntimeError(D.last_error(lib))
        if mine.get('nm'):
            t=FIRST.get(opp['class_id']) if first else None; t=t or BYCLS[opp['class_id']]; k=[i for i in t if t[i]]
            lib.swb_teacher_set_mulligan(s.t,(C.c_int64*len(k))(*k),(C.c_int*len(k))(*[t[i] for i in k]),len(k))
    def q(s):
        a=(C.c_int*112)(); v=(C.c_float*112)(); n=lib.swb_teacher_last_q(s.t,a,v,112); return {a[i]:v[i] for i in range(n)}
top=[d for d in json.load(open(X+'v3z/decks15.json'))['decks'] if d['kind']=='ranked' and d['rating']>=1600]
nm=dict(card_ids=D.expand(NM),class_id=5,nm=1)
def game(d,seed,first): return lib.swb_game_new(D.ids(sorted(d[0]['card_ids'])),d[0]['class_id'],D.ids(sorted(d[1]['card_ids'])),d[1]['class_id'],seed,first)
def view(e,s):
    p=lib.swb_env_view(e,s,1); x=json.loads(C.string_at(p)); lib.swb_free_string(p); return x

lib.swb_envs_obs.argtypes=[C.c_void_p,C.c_int,C.c_void_p,C.c_void_p]
class PBot(Bot):
    """先読みなし（cfg = pol:v3）。マリガンの表は探索 Bot と同じ"""
    def __init__(s,cfg,seed,mine,opp,first): s.nm=mine.get('nm'); s.p=model(cfg[4:]); super().__init__(cfg[4:]+':2/8',seed,mine,opp,first)
    def act(s,e):
        t0=time.time(); o=np.empty((1,1792),np.uint8); m=np.empty((1,112),np.uint8); a=None
        if lib.swb_envs_obs((C.c_void_p*1)(e),1,o.ctypes.data,m.ctypes.data): raise RuntimeError(D.last_error(lib))
        if lib.swb_env_turn(e)==0 or not hasattr(s,'go'):
            if m[0,45:61].sum()==16 and s.nm: a=super().act(e); s.times.pop()
            s.go=1
        if a is None: a=int(s.p.policy(o,m)[1].argmax())
        s.times.append(time.time()-t0); return a
def mkbot(cfg,*a): return (PBot if cfg.startswith('pol:') else Bot)(cfg,*a)
