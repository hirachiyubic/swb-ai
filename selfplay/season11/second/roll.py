# 後攻のターンの終わり方を何通りか作り、その先を数ターン打って、どれが実際によいかを測る： roll.py デッキ 種 秒 出力
import sys,time,pickle,random,json,numpy as np
from pol import *
mine,seed,sec,out=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),sys.argv[4]; rng=np.random.RandomState(seed); P=sess('/home/user/models/ac.onnx'); V=sess('/home/user/models/ens2.onnx'); TE=sc.Teacher(1,4,seed)
AH=int(sys.argv[5]) if len(sys.argv)>5 else 4; NR=4; NC=5
ob=lambda g: np.frombuffer(g.observation_v4(),np.uint8)
val=lambda X: V.run(['value'],{'obs':np.stack(X).astype(np.float32)})[0].reshape(-1)
over=lambda g: g.terminated or g.truncated
def finish(gs,T):  # 0番の手番の終わりまで
    n=0
    while True:
        L=[g for g in gs if not over(g) and g.decision_player==0]
        if not L or n>60: return
        for g,a in zip(L,pick(P,L,T,rng)): g.step(a)
        n+=1
def roll(gs):
    end=[g.turn+AH for g in gs]; n=0
    while True:
        L=[g for g,e in zip(gs,end) if not over(g) and g.turn<e]
        if not L or n>150: break
        for g,a in zip(L,pick(P,L,.5,rng)): g.step(a)
        n+=1
    r=np.zeros(len(gs)); q=[i for i,g in enumerate(gs) if not over(g)]
    for i,g in enumerate(gs):
        if over(g): r[i]=0 if g.winner not in (0,1) else (1 if g.winner==0 else -1)
    if q:
        for i,v in zip(q,val([ob(gs[i]) for i in q])): r[i]=v if gs[i].decision_player==0 else -v
    return r
O=[]; t0=time.time(); k=0
while time.time()-t0<sec:
    f=KEEP[rng.randint(14)]; a,b=D[mine],D[f]; g=sc.new_game(sorted(a['cards']),a['class_id'],sorted(b['cards']),b['class_id'],seed*100000+k,1); k+=1; seen=set(); S0=[]
    n=0
    while not over(g) and n<500:
        if g.decision_player==0 and g.turn>=2 and g.turn not in seen: seen.add(g.turn); S0.append(g.clone_game())
        g.step(pick(P,[g],.4,rng)[0]); n+=1
    for i in rng.permutation(len(S0))[:4]:
        s=S0[i]; C=[s.clone_game() for _ in range(18)]; finish(C[:3],0); finish(C[3:],1.0)
        h=s.clone_game(); m=0
        while not over(h) and h.decision_player==0 and m<60:
            try: x=TE.act(h)
            except RuntimeError: x=pick(P,[h],0,rng)[0]
            h.step(x); m+=1
        C.append(h); U={}
        for c in C:
            if not over(c) and c.decision_player==1: U.setdefault(ob(c).tobytes(),c)
        C=list(U.values())
        if len(C)<3: continue
        v=-val([ob(c) for c in C]); o=np.argsort(-v); keep=list(o[:NC-1])+([int(rng.choice(o[NC-1:]))] if len(o)>=NC else [])
        G=[C[j].clone_game() for j in keep for _ in range(NR)]; r=roll(G).reshape(len(keep),NR)
        O.append((np.stack([ob(C[j]) for j in keep]),v[keep],r,seed*100000+k,s.turn,f))
pickle.dump(O,open(out,'wb')); print(mine,seed,k,'局',len(O),'局面 %.0f秒'%(time.time()-t0))
