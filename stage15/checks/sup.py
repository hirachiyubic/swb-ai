import sys,os,time,json; sys.path.insert(0,os.path.expanduser('~/work/code'))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from card_net import CardNet, load_card, SLOTS, BAGS, ROWS
import feats
task,var,budget=sys.argv[1],sys.argv[2],int(sys.argv[3]); lr=float(sys.argv[4]) if len(sys.argv)>4 else 2e-4
torch.set_num_threads(int(os.environ.get('NT','2'))); torch.manual_seed(0)
base=load_card(torch.load('/mnt/project-files/cpu30m/run50c/steps/step_100.18M.pt',map_location='cpu',weights_only=False))
class Net(nn.Module):
    def __init__(s,n,feat,depth):
        super().__init__(); s.n=n; h1=n.body[0].out_features; h2=n.body[2].out_features
        s.fe=nn.Linear(feats.N,h1,bias=False) if feat else None
        if feat: nn.init.zeros_(s.fe.weight)
        s.bl=nn.ModuleList()
        for _ in range(depth):
            w=256 if 'n' in var else h2; b=nn.Sequential(nn.Linear(h2,w),nn.ReLU(),nn.Linear(w,h2)); nn.init.zeros_(b[2].weight); nn.init.zeros_(b[2].bias); s.bl.append(b)
    def forward(s,o):
        n=s.n; tok=(o[:,n.low].long()+256*o[:,n.low+1].long()).clamp(0,ROWS-1); e=F.embedding(tok,n.table())
        parts,at=[e[:,:n.n_slot].flatten(1)],n.n_slot
        for _,k,_,_ in BAGS: parts.append(e[:,at:at+k].sum(1)/4); at+=k
        with torch.autocast('cpu',torch.bfloat16):
            h=n.body[0](o.float()/255)+n.mix(torch.cat(parts,1))
            if s.fe is not None: h=h+s.fe(feats.extra(o).float()/255)
            h=n.body[2](h.relu()).relu()
            for b in s.bl: h=h+b(h)
        h=h.float(); return n.policy(h),torch.tanh(n.value(h)).squeeze(1)
net=Net(base,'f' in var,2 if 'd' in var else 0)
if task=='val':
    z=np.load(os.path.expanduser('~/work/d1.npz')); X=torch.from_numpy(z['X']); Y=z['Y']; res=torch.from_numpy(Y[:,0]).float(); gid=Y[:,1]; first=X[:,5]==1; M=P=None
else:
    z=np.load('/mnt/project-files/replays_s11/moves_s11_20261224.npz'); Z=z['X']; Y=z['Y']
    X=torch.from_numpy(Z[:,:1792].copy()); un=lambda a:torch.from_numpy(np.unpackbits(a,axis=1,bitorder='big')).bool()
    M,P=un(Z[:,1792:1806]),un(Z[:,1806:]); 
    print('bitorder確認 合法⊇選択',float((~P|M).all(1).float().mean())) if var=='b' else 0
    res=torch.from_numpy(Y[:,5]).float(); gid=Y[:,0]; first=X[:,5]==1
h=(gid.astype(np.int64)*2654435761%1000)<120; te=torch.from_numpy(np.flatnonzero(h)); tr=torch.from_numpy(np.flatnonzero(~h))
if task=='bc':
    ok=(M.sum(1)>1)&(P&M).any(1); tr,te=tr[ok[tr]],te[ok[te]]
def ev():
    net.eval(); L=[];V=[]
    with torch.no_grad():
        for i in te.split(4096): l,v=net(X[i]); L.append(l);V.append(v)
    v=torch.cat(V); e=(v-res[te]).square(); f=first[te]; r={'mse':e.mean(),'先':e[f].mean(),'後':e[~f].mean()}
    if task=='bc':
        l=torch.cat(L).masked_fill(~M[te],-1e9); c=P[te][torch.arange(len(te)),l.argmax(1)].float(); nl=-torch.logsumexp(torch.log_softmax(l,1).masked_fill(~P[te],-1e9),1)
        r.update(acc=c.mean(),acc先=c[f].mean(),acc後=c[~f].mean(),nll=nl.mean(),nll後=nl[~f].mean())
    return {k:round(float(x),4) for k,x in r.items()}
print(task,var,'学習',len(tr),'検証',len(te),'0:',ev(),flush=True)
opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-4,fused=True); B=2048; n=0; t0=time.time(); step=0; tot=budget
while n<tot:
    for i in tr[torch.randperm(len(tr))].split(B):
        if n>=tot: break
        for q in opt.param_groups: q['lr']=lr*min(1,(step+1)/50)*max(0.05,1-n/tot)
        l,v=net(X[i]); loss=(v-res[i]).square().mean()
        if task=='bc':
            loss=.25*loss-torch.logsumexp(torch.log_softmax(l.masked_fill(~M[i],-1e9),1).masked_fill(~P[i],-1e9),1).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.0); opt.step(); n+=len(i); step+=1
print(task,var,f'{n}例 {time.time()-t0:.0f}s',ev(),flush=True)
