# 同じ手番の「終わり方」どうしの優劣を、方策だけの早打ちで何度も最後まで打って測り、価値の順位づけと比べる
import sys,random,numpy as np,torch,json,time
sys.path[:0]=['/home/user/swb-ai/stage4','/home/user/swb-ai/stage2']
from exit_common import *
import swb_core as sc
sc.load_bundle(bundle_path('/home/user/swb-core')); torch.set_num_threads(1)
pid,secs,NR=int(sys.argv[1]),float(sys.argv[2]),128
N={n:load_model(f'/home/user/{n}.onnx').eval() for n in('u88114','cand')}
dk=Decks('/home/user/swb-ai/data/opponent_decks.json','Nightmare-Champ',{},weighting='uniform')
rng=random.Random(500+pid);torch.manual_seed(50+pid);net=NetEval(sc,N['u88114'],torch.device('cpu'))
@torch.no_grad()
def roll(gs):
    live=list(range(len(gs)));res=[0]*len(gs);k=0
    while live and k<3000:
        k+=1
        o=np.frombuffer(b''.join(gs[i].observation_v4() for i in live),np.uint8).reshape(-1,OBS)
        m=np.frombuffer(b''.join(gs[i].mask() for i in live),np.uint8).reshape(-1,A)
        lg,_=N['u88114'](torch.from_numpy(o.copy()).float())
        a=torch.distributions.Categorical(logits=lg.masked_fill(~torch.from_numpy(m.copy()).bool(),-1e9)).sample().tolist()
        nx=[]
        for i,x in zip(live,a):
            _,te,tr=gs[i].step(x)
            if te: res[i]=gs[i].winner
            elif tr: res[i]=None
            else: nx.append(i)
        live=nx
    return res
out=[];T=time.time()+secs
while time.time()<T:
    d=dk.sample(rng);s=rng.randrange(1<<60)
    g=sc.Game(dk.me[0],dk.me[1],d[0],d[1],s);g.reset(s)
    ts=[make_teacher(sc,2,8,s+i,net,.5) for i in(0,1)]
    while time.time()<T:
        ac=g.legal_actions();me=g.decision_player
        if len(ac)>1:
            an=ts[me].analyze(g);act=an['action']
            q=sorted(dict(an['q']).items(),key=lambda t:-t[1])
            if g.turn>=3 and not an.get('trivial') and len(q)>=3 and rng.random()<.1:
                sib=[]
                for a0,q0 in [q[0],q[1],rng.choice(q[2:])]:
                    c=g.clone_game();t=make_teacher(sc,2,8,rng.randrange(1<<60),net,.5);a=a0;te=False;tn=g.turn
                    while True:
                        _,te,tr=c.step(int(a))
                        if te or tr or c.turn!=tn: break
                        l=c.legal_actions();a=l[0] if len(l)==1 else t.act(c)
                    if te or tr or c.decision_player==me: continue
                    sib.append((q0,c))
                if len(sib)>=2:
                    X=torch.from_numpy(np.stack([np.frombuffer(c.observation_v4(),np.uint8) for _,c in sib])).float()
                    with torch.no_grad(): v={n:(-N[n](X)[1]).tolist() for n in N}
                    sd=[rng.randrange(1<<60) for _ in range(NR)];gs=[c.resampled(me,x) for _,c in sib for x in sd];r=roll(gs)
                    z=np.array([0 if w is None else(1 if w==me else -1) for w in r]).reshape(len(sib),NR)
                    out.append(dict(turn=g.turn,q=[x for x,_ in sib],v0=v['u88114'],v1=v['cand'],h1=z[:,::2].mean(1).tolist(),h2=z[:,1::2].mean(1).tolist()))
        else: act=ac[0]
        _,te,tr=g.step(int(act))
        if te or tr: break
    json.dump(out,open(f'/home/user/an3_{pid}.json','w'))
