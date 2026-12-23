# 実戦の1ターン目から BOT2 に打ち直させ、相手の席を打つモデルだけを替えて、実戦の勝率に近づくかを見る
#   pilot.py 秒 種 出力.json 自分の席 相手のクラス番号 相手役…    相手役は 価値モデル または 価値モデル+方策:重み（/home/user/models の名前）
import sys,os,json,gzip,random,time,math,pickle,ctypes as C,multiprocessing as mp
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import branch as B
import numpy as np
MD={}
def model(n):
    if n not in MD: MD[n]=B.D.Model(f'/home/user/models/{n}.onnx',1)
    return MD[n]
def bonus(env,pm,w):
    """C# の PriorBonus と同じ：合法手だけで正規化した対数確率 × 重み。効果の選択には足さない"""
    o=(C.c_uint8*1792)(); p=B.L.swb_env_eval(env,o,None)
    if not p: raise RuntimeError(B.D.last_error(B.L))
    acts=json.loads(C.string_at(p).decode()); B.L.swb_free_string(p)
    if len(acts)<=1 or any('choose' in json.dumps(a) for a in acts): return None
    l=pm.sess.run(['logits'],{'obs':np.frombuffer(o,np.uint8).astype(np.float32)[None]})[0][0]; ids=[a['action'] for a in acts]
    z=l[ids].max()+math.log(np.exp(l[ids]-l[ids].max()).sum()); q=(C.c_float*112)()
    for a in ids: q[a]=w*max(-6.,float(l[a]-z))
    return q
def job(j):
    f,us,who,seed=j
    if B.S is None:
        B.init(); B.L.swb_env_eval.argtypes=[C.c_void_p]*3; B.L.swb_env_eval.restype=C.c_void_p
    try:
        d=json.load(gzip.open(f,'rt')); x=B.spec(d,us,int(os.environ.get('TURN','1')))  # TURN は打ち直しを始める自分のターン
        if not x: return None
        root=B.L.swb_env_open(x[0].encode()); val,_,pr=who.partition('+'); pn,_,w=pr.partition(':'); dk=x[1]
        T=[B.D.Bot(B.L,B.CFG,seed*2+i+1,model('m3' if i==0 else val),.5,B.cls(dk[1-i]),dk[1-i]) for i in (0,1)]; env=B.L.swb_env_sample(T[0].t,root,seed); B.L.swb_env_free(root)
        if not env: raise RuntimeError(B.D.last_error(B.L))
        while (s:=B.L.swb_env_status(env))<2:
            if s==1 and pn:
                q=bonus(env,model(pn),float(w)); B.L.swb_teacher_set_prior(T[1].t,q,112 if q else 0)
            if B.L.swb_env_step(env,T[s].act(env)): raise RuntimeError(B.D.last_error(B.L))
        B.L.swb_env_free(env); [t.close() for t in T]
        return who,d['gameId'],(.5 if s==4 else int(s==2)),d['_meta']['winnerSeat']==us
    except Exception as e: return 'ERR',repr(e)[:200],0,0
if __name__=='__main__':
    sec,sd,out,us,c,W=float(sys.argv[1]),int(sys.argv[2]),sys.argv[3],int(sys.argv[4]),int(sys.argv[5]),sys.argv[6:]
    F=[B.G+'/'+n for n in sorted(os.listdir(B.G)) if n.endswith('.gz')]; AD=json.load(open('/home/user/loop/agent_decks.json')); P=[]
    for f in F:
        d=json.load(gzip.open(f,'rt')); m=d['_meta']; o=AD.get(m['secondAgentId' if us==0 else 'firstAgentId'])
        if d['_us']==us and o and B.cls(o)==c: P.append(f)
    random.Random(sd).shuffle(P); print('対局',len(P),flush=True); J=[(f,us,w,sd*1000+i) for i,f in enumerate(P) for w in W]; t0=time.time(); R=[]
    with mp.get_context('spawn').Pool(int(os.environ.get('WK','4'))) as Q:
        for x in Q.imap(job,J):
            if x: R.append(x)
            if time.time()-t0>sec: Q.terminate(); break
    json.dump(R,open(out,'w'))
    for w in [*W,'ERR']:
        x=[r for r in R if r[0]==w]
        if x: print(w,len(x),'局 打ち直し%.2f 同じ対局の実戦%.2f'%(sum(r[2] for r in x)/len(x),sum(r[3] for r in x)/len(x)),x[0][1] if w=='ERR' else '',flush=True)
