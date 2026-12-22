import sys,glob,numpy as np,torch
sys.path[:0]=['/home/user/swb-ai/stage4','/home/user/swb-ai/stage2']
from exit_common import load_model
P={k:[] for k in('obs','outcome','turn','game','mine','opp_class')}; off=0
for f in sorted(glob.glob('/home/user/data1/shard_*.npz')):
    z=np.load(f)
    for k in P: P[k].append(z[k].astype(np.int64)+off if k=='game' else z[k])
    off+=int(z['n_games'])
D={k:np.concatenate(v) for k,v in P.items()}; z=D['outcome'].astype(float); g=D['game']; G=off
print('games',G,'pos',len(z))
V={}
torch.set_num_threads(4)
nets={}
for n in('u88114','cand'):
    net=load_model(f'/home/user/{n}.onnx').eval(); nets[n]=net
    with torch.no_grad(): 
        h=torch.cat([net.value(net.body(torch.from_numpy(D['obs'][i:i+4096]).float()/255)).squeeze(-1) for i in range(0,len(z),4096)]).numpy()
    V[n]=h
d=[(a-b).abs().mean().item()/b.abs().mean().item() for a,b in zip(nets['cand'].parameters(),nets['u88114'].parameters())]
print('rel weight change',dict(zip([n for n,_ in nets['cand'].named_parameters()],np.round(d,4))))
def fit(h,y,m):
    a=torch.tensor([1.,0.],requires_grad=True);H=torch.tensor(h[m]).float();Y=torch.tensor(y[m]).float()
    o=torch.optim.LBFGS([a],max_iter=50)
    def c(): o.zero_grad();l=((torch.tanh(a[0]*H+a[1])-Y)**2).mean();l.backward();return l
    o.step(c);return a.detach().numpy()
def auc(s,y):
    r=np.empty(len(s));r[np.argsort(s)]=np.arange(len(s));p=y>0
    return (r[p].mean()-(p.sum()-1)/2)/(~p).sum()
err={}
for n,h in V.items():
    v=np.tanh(h);cal=np.zeros_like(v)
    for k in(0,1):
        a=fit(h,z,g%2==k);cal[g%2!=k]=np.tanh(a[0]*h[g%2!=k]+a[1])
        print(n,'fit slope/bias',a)
    err[n]=(v-z)**2;err[n+'_cal']=(cal-z)**2
    print(n,'mse %.4f cal-mse %.4f auc %.4f std %.3f meanabs %.3f'%(err[n].mean(),err[n+'_cal'].mean(),auc(h,z),v.std(),abs(v).mean()))
rng=np.random.default_rng(0)
cnt=np.bincount(g,minlength=G)
for a,b in(('u88114','cand'),('u88114','u88114_cal'),('u88114_cal','cand_cal'),('u88114_cal','cand')):
    s=np.bincount(g,err[a]-err[b],minlength=G);bs=[]
    for _ in range(2000):
        i=rng.integers(0,G,G);bs.append(s[i].sum()/cnt[i].sum())
    print(a,'-',b,'gain %.4f  90%%CI %.4f..%.4f'%(s.sum()/cnt.sum(),*np.quantile(bs,[.05,.95])))
t=D['turn']
for lo,hi in((0,6),(7,12),(13,99)):
    m=(t>=lo)&(t<=hi);print('turn',lo,hi,m.sum(),{n:(round(err[n][m].mean(),3),round(auc(V[n][m],z[m]),3)) for n in V})
print('corr',np.corrcoef(np.tanh(V['u88114']),np.tanh(V['cand']))[0,1])
