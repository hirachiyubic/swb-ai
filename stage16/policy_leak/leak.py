"""候補から漏れた良い手の調査。python leak.py OUT 担当 秒
対局の途中の局面で、打てる手すべてを同じ世界の先打ち（方策、DEP 手番先）で採点（種 A・B の 2 組）し、設定ごとに選んだ手・候補を記録する"""
import os; os.environ.setdefault('FFI','/home/user/x/ffi6.so')
from h import *
import random
lib.swb_teacher_rollout.argtypes=[C.c_void_p,C.c_void_p,C.c_void_p,C.c_int,C.c_int,C.c_int,C.c_uint64,C.c_void_p]
lib.swb_teacher_last_roll.argtypes=[C.c_void_p,C.c_void_p,C.c_void_p,C.c_int]
K=os.environ.get('KD','v4'); W=int(os.environ.get('W','48')); DEP=int(os.environ.get('DEP','4')); P=float(os.environ.get('PP','0.12'))
ARMS=dict(s=f'{K}:4/16',rk=f'{K}:32/128',wide=f'{K}:32/512,node_cap=400000',light=f'{K}:4/16,alpha=1,roll_worlds=64')
def roll(b,e,acts,seed,w=W,d=DEP):
    a=(C.c_int*len(acts))(*acts); v=(C.c_float*len(acts))()
    if lib.swb_teacher_rollout(b.t,e,a,len(acts),w,d,seed,v): raise RuntimeError(D.last_error(lib))
    return [round(x,4) for x in v]
def lroll(b):
    a=(C.c_int*112)(); v=(C.c_float*112)(); n=lib.swb_teacher_last_roll(b.t,a,v,112); return [a[i] for i in range(n)]
def obs(e):
    o=np.empty((1,1792),np.uint8); m=np.empty((1,112),np.uint8)
    if lib.swb_envs_obs((C.c_void_p*1)(e),1,o.ctypes.data,m.ctypes.data): raise RuntimeError(D.last_error(lib))
    return o,m
if __name__=='__main__':
    out,me,lim=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); fn=f'{out}.{me}.jsonl'; T0=time.time(); net=model(K)
    g=me+16*(json.loads(open(fn).readlines()[-1])['g']//16+1 if os.path.exists(fn) and os.path.getsize(fn) else 0)
    while time.time()-T0<lim:
        rng=random.Random(g); foe=top[g*37%len(top)]; first=(g//16)&1; d=[nm,foe]; e=game(d,5000000+g,first)
        B=[Bot(ARMS['s'],g*2+s+1,d[s],d[1-s],first==s) for s in (0,1)]; n=0
        while (p:=lib.swb_env_status(e)) in (0,1) and n<400 and time.time()-T0<lim:
            n+=1; t=lib.swb_env_turn(e)
            if t>0 and rng.random()<P:
                o,m=obs(e); lg=net.policy(o,m)[1][0]; acts=[a for a in range(112) if m[0,a] and lg[a]>-1e8]
                if len(acts)>1:
                    pick={'pol':int(lg.argmax())}; tm={}; nq={}; lc=[]
                    for i,(k,c) in enumerate(ARMS.items()):
                        b=Bot(c,g*1000+n*7+i,d[p],d[1-p],first==p); pick[k]=int(b.act(e)); tm[k]=round(sum(b.times),2); q=b.q(); nq[k]=len(q)
                        if k=='light': lc=lroll(b); 
                        b.close()
                    t1=time.time(); al=sorted(set(acts)|set(pick.values())|set(lc)); sd=g*1000+n
                    A=roll(B[p],e,al,sd*2); Bv=roll(B[p],e,al,sd*2+1); tm['judge']=round(time.time()-t1,1); x=np.array([lg[a] for a in al],float); x=np.where(x<-1e8,-50,x-lg.max())
                    open(fn,'a').write(json.dumps(dict(g=g,n=n,t=t,side=p,first=int(first==p),foe=foe['class_id'],acts=al,lg=[round(float(y),2) for y in x],A=A,B=Bv,pick=pick,lc=lc,nq=nq,tm=tm))+'\n')
            lib.swb_env_step(e,B[p].act(e))
        for x in B: x.close()
        lib.swb_env_free(e); g+=16
