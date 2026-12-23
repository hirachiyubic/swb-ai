# 実戦の自分の手番から続きを打ち直し、「その手番だけ超進化（またはエクストラPP）を禁じる」と勝率がどう変わるかを測る
#   branch.py 秒 種 出力.json 条件…   条件は S6 S7 S8（後攻の超進化、数字は自分のターン） s7 s8（先攻） X1 X2 X3（後攻のエクストラPP）
#   HC は1ターン目からタイトロープキャットを持っている後攻、HN は持っていない後攻で、エクストラPPを3ターン目の終わりまで禁じる
# 伏せ札は登録デッキから seed ごとに引き直す。同じ局面・同じ seed で「そのまま」と「禁じる」を打つ。そのままの側が使わなかった局面は数えない
import sys,os,json,gzip,glob,random,time,types,pickle,collections,ctypes as C,multiprocessing as mp
sys.modules['swb_core']=types.SimpleNamespace(load_bundle=lambda *a:None)
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),'..','..')); sys.path[:0]=[ROOT+'/selfplay',ROOT+'/selfplay/replays']
G=os.environ.get('G','/home/user/loop/g5'); MODEL=os.environ.get('MODEL','/home/user/models/m3.onnx'); LIB=os.environ.get('LIB'); CFG=os.environ.get('CFG','2/8,lethal_nodes=20000,lethal_worlds=2')
SUPER=range(106,111); XPP=111  # swb-core env.rs の SUPER_EVOLVE_OFFSET と USE_EXTRA_PP
S=None
def cls(d): return int(collections.Counter(str(x)[3] for x in d if str(x)[3]!='0').most_common(1)[0][0])
def init():
    global S,L,D,RD,M,AD
    import search_duel as D, replay2data as RD
    L=D.load_lib(LIB); S=RD.Spec(); M=D.Model(MODEL,1); AD=json.load(open('/home/user/loop/agent_decks.json'))
    L.swb_env_open.restype=C.c_void_p; L.swb_env_open.argtypes=[C.c_char_p]
    L.swb_env_sample.restype=C.c_void_p; L.swb_env_sample.argtypes=[C.c_void_p,C.c_void_p,C.c_uint64]
    L.swb_teacher_set_prior.argtypes=[C.c_void_p,C.POINTER(C.c_float),C.c_int]
def spec(d,seat,t):
    F=d['replayFrames']; me=('first','second')[seat]; m=d['_meta']; dk=[AD.get(m['firstAgentId']),AD.get(m['secondAgentId'])]
    ls=[l for l in d['logs'] if l['seat']==seat and l['actionType'] in('move','end_turn') and F[l['seq']][me]['turnCount']==t]
    if not ls or None in dk: return None
    cv=RD.convert_frame(d,ls[0]['seq'],seat,dk)
    for z in d['logs']:
        if z['seq']<ls[0]['seq'] and 'エクストラPP' in z['description']:
            q=('first','second')[z['seat']]; cv['battle'][q]['extraPpEarlyUsed' if F[z['seq']][q]['turnCount']<=5 else 'extraPpLateUsed']=True
    s=S.build(cv); return (s,dk if seat==0 else dk[::-1]) if s.startswith('{') else None  # 作り直した局面では、こちらがいつも席 0 になる
def play(root,dk,ban,seed,seat=0):
    """1局。(勝ち, 最初の手番で禁じる対象を使ったか) を返す"""
    B=[D.Bot(L,CFG,seed*2+i+1,M,.5,cls(dk[1-i]),dk[1-i]) for i in (0,1)]
    env=L.swb_env_sample(B[seat].t,root,seed)
    if not env: [b.close() for b in B]; raise RuntimeError(D.last_error(L))
    acts=SUPER if ban[0]=='S' else (XPP,); used=False; first=True
    hold=ban[0]=='H'  # H は1〜3ターン目を通して禁じる
    if ban[1]:
        p=(C.c_float*112)(); 
        for a in acts: p[a]=-10
        L.swb_teacher_set_prior(B[seat].t,p,112)
    try:
        while (s:=L.swb_env_status(env))<2:
            if first and (s!=seat if not hold else s==seat and (L.swb_env_turn(env)+1)//2>3):
                first=False; L.swb_teacher_set_prior(B[seat].t,None,0)
            a=B[s].act(env)
            if first and s==seat and a in acts: used=True
            if L.swb_env_step(env,a): raise RuntimeError(D.last_error(L))
    finally:
        L.swb_env_free(env); [b.close() for b in B]
    return (.5 if s==4 else int(s-2==seat)),used
def job(j):
    f,seat,t,cond,seed=j
    if S is None: init()
    try:
        d=json.load(gzip.open(f,'rt')); x=spec(d,seat,t)
        if not x: return None
        root=L.swb_env_open(x[0].encode())
        if not root: return None
        try:
            k=cond[0].upper(); a,used=play(root,x[1],(k,False),seed)
            if not used: return cond,d['gameId'],0,None,None
            b,_=play(root,x[1],(k,True),seed); return cond,d['gameId'],1,a,b
        finally: L.swb_env_free(root)
    except Exception as e: return ('ERR',repr(e)[:200],0,None,None)
CAT=10752110
def ok(f,me,cond):
    if cond[0].upper()=='S': return f[me]['sep']>0
    return f[me]['canUseExtraPp'] and (cond[0]=='X' or any(c['cardId']==CAT for c in f[me+'Hand'])==(cond=='HC'))
def positions(cond):
    seat=0 if cond[0].islower() else 1; t=1 if cond[0]=='H' else int(cond[1:]); o=[]
    for f in sorted(glob.glob(G+'/*.gz')):
        d=json.load(gzip.open(f,'rt'))
        if d['_us']!=seat: continue
        me=('first','second')[seat]
        fr=[l for l in d['logs'] if l['seat']==seat and l['actionType'] in('move','end_turn') and d['replayFrames'][l['seq']][me]['turnCount']==t][:1]
        if fr and ok(d['replayFrames'][fr[0]['seq']],me,cond): o.append((f,seat,t,cond))
    return o
if __name__=='__main__':
    sec,sd,out,cs=float(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4:]; P=[positions(c) for c in cs]; print({c:len(p) for c,p in zip(cs,P)},flush=True)
    r=random.Random(sd); J=[]
    for p in P: r.shuffle(p)
    for i in range(4000):
        for p in P: J.append((*p[i%len(p)],sd*100000+i))
    t0=time.time(); R=[]
    with mp.get_context('spawn').Pool(int(os.environ.get('WK','4'))) as Q:
        for x in Q.imap(job,J):
            if x: R.append(x)
            if len(R)%8==0: json.dump(R,open(out,'w'))
            if time.time()-t0>sec: Q.terminate(); break
    json.dump(R,open(out,'w'))
