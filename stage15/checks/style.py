import sys,os,time,json; sys.path.insert(0,os.path.expanduser('~/work/code'))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from card_net import CardNet, load_card, SLOTS, BAGS, ROWS
import feats
task,var,budget=sys.argv[1],sys.argv[2],int(sys.argv[3]); lr=float(sys.argv[4]) if len(sys.argv)>4 else 2e-4
torch.set_num_threads(int(os.environ.get('NT','2'))); torch.manual_seed(0)
base=load_card(torch.load('/mnt/project-files/cpu30m/run50c/steps/step_100.18M.pt',map_location='cpu',weights_only=False))
from fastnet import Space, prep
from share import write_bin
net=load_card(torch.load('/root/work/deep0.pt',weights_only=False)); minr=int(var)
if task=='val':
    z=np.load(os.path.expanduser('~/work/d1.npz')); X=torch.from_numpy(z['X']); Y=z['Y']; res=torch.from_numpy(Y[:,0]).float(); gid=Y[:,1]; first=X[:,5]==1; M=P=None
else:
    z=np.load('/mnt/project-files/replays_s11/moves_s11_20261224.npz'); Z=z['X']; Y=z['Y']
    X=torch.from_numpy(Z[:,:1792].copy()); un=lambda a:torch.from_numpy(np.unpackbits(a,axis=1,bitorder='big')).bool()
    M,P=un(Z[:,1792:1806]),un(Z[:,1806:]); 
    print('bitorder確認 合法⊇選択',float((~P|M).all(1).float().mean())) 
    res=torch.from_numpy(Y[:,5]).float(); gid=Y[:,0]; first=X[:,5]==1
h=(gid.astype(np.int64)*2654435761%1000)<120; te=torch.from_numpy(np.flatnonzero(h)); tr=torch.from_numpy(np.flatnonzero(~h))
if task=='bc':
    ok=(M.sum(1)>1)&(P&M).any(1); tr,te=tr[ok[tr]],te[ok[te]]
def fw(o):
    with torch.autocast('cpu',torch.bfloat16): l,v=net(o.float())
    return l.float(),v.float()
def ev():
    net.eval(); L=[];V=[]
    with torch.no_grad():
        for i in te.split(4096): l,v=fw(X[i]); L.append(l);V.append(v)
    v=torch.cat(V); e=(v-res[te]).square(); f=first[te]; r={'mse':e.mean(),'先':e[f].mean(),'後':e[~f].mean()}
    if task=='bc':
        l=torch.cat(L).masked_fill(~M[te],-1e9); c=P[te][torch.arange(len(te)),l.argmax(1)].float(); nl=-torch.logsumexp(torch.log_softmax(l,1).masked_fill(~P[te],-1e9),1)
        r.update(acc=c.mean(),acc先=c[f].mean(),acc後=c[~f].mean(),nll=nl.mean(),nll後=nl[~f].mean())
    return {k:round(float(x),4) for k,x in r.items()}
tr=tr[torch.from_numpy(Y[:,6]>=minr)[tr]]
print(task,var,'学習',len(tr),'検証',len(te),'0:',ev(),flush=True)
opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-4,fused=True); B=2048; n=0; t0=time.time(); step=0; tot=budget
while n<tot:
    for i in tr[torch.randperm(len(tr))].split(B):
        if n>=tot: break
        for q in opt.param_groups: q['lr']=lr*min(1,(step+1)/50)*max(0.05,1-n/tot)
        l,v=fw(X[i]); loss=(v-res[i]).square().mean()
        if task=='bc':
            loss=.25*loss-torch.logsumexp(torch.log_softmax(l.masked_fill(~M[i],-1e9),1).masked_fill(~P[i],-1e9),1).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.0); opt.step(); n+=len(i); step+=1
print(task,var,f'{n}例 {time.time()-t0:.0f}s',ev(),flush=True)

from pathlib import Path
sp=Space({**torch.load('/root/work/code/space.pt',weights_only=False)['args']},torch.load('/root/work/code/space.pt',weights_only=False)['features'])
write_bin(Path(f'/root/work/code/style{minr}.bin'),sp.pack(net.state_dict()),True,games=0)
