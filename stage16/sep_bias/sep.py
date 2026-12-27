# 超進化1回ぶんの価値：形勢判断の見積もり と 実際（v4同士を最後まで打つ）を同じ局面で比べる
import sys,json,time,numpy as np
sys.path.insert(0,'nr/native/fasttoken'); from fasttoken import Fast
import swb_core as sc; sc.load_bundle('tok/bundle.json')
lim,seed,out=float(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
me=json.load(open('tok/focus_nightmare.json')); D=json.load(open('tok/decks15.json'))['decks']; W=np.array([d.get('w',1) for d in D],float); W/=W.sum()
F=Fast('v4.tkn'); rng=np.random.default_rng(seed)
dp=lambda g:g.decision_player() if callable(g.decision_player) else g.decision_player
turn=lambda g:g.turn() if callable(g.turn) else g.turn
done=lambda g:g.terminated or g.truncated
A=112
def obsmask(L):
    """L: [game, cut0] cut0 = 0番から取り上げた超進化の数"""
    o=np.stack([np.frombuffer(g.observation_v4(),np.uint8) for g,_ in L]).copy(); m=np.stack([np.frombuffer(g.mask(),np.uint8) for g,_ in L]).copy(); p=np.array([dp(g) for g,_ in L])
    for i,(g,c) in enumerate(L):
        if c:
            k=16 if p[i]==0 else 18; o[i,k]=max(0,int(o[i,k])-c)
            if p[i]==0 and o[i,16]==0: m[i,106:111]=0
    # エクストラPPの本番ルール
    held=np.flatnonzero((o[:,30]&32!=0)&(o[:,3]==1))
    if len(held):
        use=m[held]&(o[held,657:657+2*A:2]>>5&1); s=use.any(1); m[held[s]]=use[s]
    ix=np.flatnonzero(m[:,A-1]); h=o[ix][:,92:182].reshape(-1,9,10); cl=((h[...,:2].any(2))&(h[...,2]==o[ix,12][:,None]+1)).any(1)
    for i in ix[~cl]:
        g=L[i][0].clone_game(); g.step(A-1); fl=np.frombuffer(g.observation_v4(),np.uint8)[657:657+2*A:2]
        if not(np.frombuffer(g.mask(),np.uint8)&(fl>>5&1)).any(): m[i,A-1]=0
    return o,m,p
def play(L,hook=None):
    act=[x for x in L if not done(x[0])]
    while act:
        if hook: hook(act)
        o,m,p=obsmask(act); lg=F.policy(o,m)[1]; lg=np.where(m>0,lg,-1e9); a=(lg+rng.gumbel(size=lg.shape)).argmax(1)
        for x,b in zip(act,a): x[0].step(int(b))
        act=[x for x in act if not done(x[0])]
res=lambda g:0 if g.winner is None else (1 if g.winner==0 else -1)
t0=time.time(); h=open(out,'a')
while time.time()-t0<lim:
    G=[]; S={}
    for q in range(48):
        d=D[rng.choice(len(D),p=W)]; G.append([sc.new_game(sorted(me['card_ids']),5,sorted(d['card_ids']),d['class_id'],int(rng.integers(1<<40)),q%2),0,d['class_id'],q%2,-1,[]])
    L=[[x[0],0] for x in G]; ref={id(l):x for l,x in zip(L,G)}
    def hook(act):
        for l in act:
            x=ref[id(l)]; t=turn(l[0])
            if t!=x[4]:
                x[4]=t
                if t>=6: x[5].append((t,dp(l[0]),l[0].clone_game()))
    play(L,hook)
    J=[]
    for x in G:
        r=res(x[0]); c=[]
        for t,p,g in x[5]:
            o=np.frombuffer(g.observation_v4(),np.uint8); s=int(o[16] if p==0 else o[18]); os=int(o[18] if p==0 else o[16])
            c.append((t,p,g,s,os,o))
        if not c: continue
        V=F(np.stack([y[5] for y in c]))
        for y,v in zip(c,V): h.write(json.dumps(['cal',x[2],x[3],y[0],y[1],y[3],y[4],float(v if y[1]==0 else -v),r])+'\n')
        c=[y for y in c if y[3]>=1]
        for i in rng.permutation(len(c))[:3]: J.append((x,c[i]))
    R=[]
    for x,y in J:
        for cut in(0,1):
            for _ in range(2): R.append([y[2].clone_game(),cut])
    play(R)
    o=[]
    for x,y in J:
        a=y[5].copy(); k=16 if y[1]==0 else 18; a[k]-=1; o+=[y[5],a]
    V=F(np.stack(o)).reshape(-1,2)
    for i,(x,y) in enumerate(J):
        sg=1 if y[1]==0 else -1; r=[res(R[4*i+j][0]) for j in range(4)]
        h.write(json.dumps(['cut',x[2],x[3],y[0],y[1],y[3],y[4],float(sg*V[i,0]),float(sg*V[i,1]),(r[0]+r[1])/2,(r[2]+r[3])/2])+'\n')
    h.flush()
