# 同じ局面の探索で評価された葉を集め、2つの価値が葉どうしの差をどう付けるかを比べる
import sys,random,numpy as np,torch,json,time,threading
sys.path[:0]=['/home/user/swb-ai/stage4','/home/user/swb-ai/stage2']
from exit_common import *
import swb_core as sc
sc.load_bundle(bundle_path('/home/user/swb-core')); torch.set_num_threads(1)
N={n:load_model(f'/home/user/{n}.onnx').eval() for n in('u88114','cand')}
dk=Decks('/home/user/swb-ai/data/opponent_decks.json','Nightmare-Champ',{},weighting='uniform')
class Cap(NetEval):
    rec=None
    def _call(self,n,*a):
        super()._call(n)
        if self.rec is not None: self.rec.append(self.obs[:int(n)*OBS].reshape(-1,OBS).copy())
rows=[];lock=threading.Lock();T=time.time()+float(sys.argv[1])
def work(t):
    rng=random.Random(t); a,b=Cap(sc,N['u88114'],torch.device('cpu')),Cap(sc,N['cand'],torch.device('cpu'))
    while time.time()<T:
        d=dk.sample(rng);s=rng.randrange(1<<60)
        g=sc.Game(dk.me[0],dk.me[1],d[0],d[1],s);g.reset(s)
        play=[make_teacher(sc,2,8,s+i,a,.5) for i in(0,1)]
        while time.time()<T:
            ac=g.legal_actions()
            if len(ac)>1:
                if rng.random()<.12:
                    sd=rng.randrange(1<<60);a.rec=[]
                    i0=make_teacher(sc,2,8,sd,a,.5).analyze(g);R=a.rec;a.rec=None
                    if not i0.get('trivial') and R:
                        i1=make_teacher(sc,2,8,sd+1,a,.5).analyze(g);i2=make_teacher(sc,2,8,sd,b,.5).analyze(g)
                        q0,q2=dict(i0['q']),dict(i2['q'])
                        L=R[0]
                        with torch.no_grad(): v={n:N[n](torch.from_numpy(L).float())[1].numpy() for n in N}
                        x,y=v['u88114'],v['cand']
                        if len(x)>5:
                            with lock: rows.append(dict(turn=g.turn,n=len(x),m0=float(x.mean()),m1=float(y.mean()),s0=float(x.std()),s1=float(y.std()),sd=float((y-x).std()),c=float(np.corrcoef(x,y)[0,1]) if x.std()>1e-4 and y.std()>1e-4 else None,seed=i0['action']==i1['action'],model=i0['action']==i2['action'],loss=max(q0.values())-q0.get(i2['action'],np.nan)))
                act=play[g.decision_player].analyze(g)['action']
            else: act=ac[0]
            _,te,tr=g.step(int(act))
            if te or tr: break
th=[threading.Thread(target=work,args=(i,)) for i in range(4)];[t.start() for t in th];[t.join() for t in th]
json.dump(rows,open('/home/user/an2.json','w'))
f=lambda k:np.array([r[k] for r in rows if r[k] is not None],float)
print(len(rows),'decisions')
print('between-decision std of mean',f('m0').std(),f('m1').std(),'std of change of mean',(f('m1')-f('m0')).std())
print('within std median',np.median(f('s0')),np.median(f('s1')),'within change std',np.median(f('sd')),'ratio',np.median(f('sd')/np.maximum(f('s0'),1e-3)))
print('within corr median',np.median(f('c')),'mean',f('c').mean())
print('same move: seed',f('seed').mean(),'model',f('model').mean(),'q-loss mean',np.nanmean(f('loss')))
