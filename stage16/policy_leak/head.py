import sys,glob; sys.path.insert(0,'/home/user/x/v3z')
import numpy as np,torch,tokennet as TN,math,time; torch.manual_seed(0); torch.set_num_threads(4)
Z=[np.load(f) for f in sorted(glob.glob('d1/*.npz'))]; cat=lambda k:torch.from_numpy(np.concatenate([z[k] for z in Z]))
obs,q,g=cat('obs'),cat('q'),cat('g').numpy(); ok=~q.isnan(); q=torch.where(ok,q,torch.tensor(-9.)); N=len(obs); net=TN.load(torch.load('v4.pt',map_location='cpu',weights_only=False)).eval()
G=[];H=[]; h1=net.q.register_forward_hook(lambda m,i,o:G.append(i[0].float())); h2=net.k.register_forward_hook(lambda m,i,o:H.append(i[0].float()))
lo=[]; I=[]
with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16):
    for i in range(0,N,512):
        l=net(obs[i:i+512],ok[i:i+512],128)[0]; lo.append(l.float()); b,a=ok[i:i+512].nonzero(as_tuple=True); I.append(torch.stack([b+i,a]))
        # ab, aa は nonzero の順
h1.remove();h2.remove(); G=torch.cat(G);H=torch.cat(H); I=torch.cat(I,1); lo=torch.cat(lo)
def logits(m,g_,h_,b,a,n):
    s=(m[0](g_).index_select(0,b)*m[1](h_)).sum(1)/math.sqrt(256); return torch.full((n,112),-1e9).index_put((b,a),s)
import copy
hd=torch.nn.ModuleList([copy.deepcopy(net.q),copy.deepcopy(net.k)]).float()
with torch.no_grad(): L=logits(hd,G,H,I[0],I[1],N)
print('再計算の一致',((L.argmax(1)==lo.argmax(1)).float().mean()))
top=q.max(1)[0]; reg=lambda l:top-q.gather(1,l.masked_fill(~ok,-1e9).argmax(1,keepdim=True))[:,0]
lp0=torch.log_softmax(L,1); r0=reg(L); fold=torch.tensor([hash((int(x),7))%5 for x in g]); st=torch.cat([torch.zeros(1,dtype=torch.long),ok.sum(1).cumsum(0)])
def fit(tr,wt,tau,l2,lr,steps,clampv=-4):
    m=copy.deepcopy(hd); p0=[p.detach().clone() for p in m.parameters()]; opt=torch.optim.Adam(m.parameters(),lr=lr); w=torch.where(r0>.04,wt,1.)
    tg=torch.softmax((lp0.clamp(min=clampv)+(q-top[:,None])/tau).masked_fill(~ok,-1e9),1)
    pos=torch.full((N,),-1); 
    for s in range(steps):
        idx=tr[torch.randint(len(tr),(1024,))]; rows=torch.cat([torch.arange(st[i],st[i+1]) for i in idx.tolist()]); b=torch.repeat_interleave(torch.arange(1024),ok[idx].sum(1)); lp=torch.log_softmax(logits(m,G[idx],H[rows],b,I[1][rows],1024),1).clamp(min=-30); t=tg[idx]
        loss=((t*(t.clamp(min=1e-9).log()-lp)).masked_fill(~ok[idx],0).sum(1)*w[idx]).sum()/w[idx].sum()+l2*sum(((p-o)**2).sum() for p,o in zip(m.parameters(),p0))
        for z in opt.param_groups: z['lr']=lr*(1-.9*s/steps)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return logits(m,G,H,I[0],I[1],N)
def cv(name,frac=1.,**k):
    d=torch.zeros(N); a=0; nf=2
    for f in range(nf):
        tr=(fold!=f).nonzero()[:,0]; tr=tr[torch.randperm(len(tr))[:int(len(tr)*frac)]]; te=fold==f; l=fit(tr,**k); r=reg(l); d[te]=(r-r0)[te]; a+=(r-r0)[tr].mean()*50/nf
    te=fold<nf; print(name,f'確認用 {50*r0[te].mean():.2f} → {50*(r0+d)[te].mean():.2f} ({50*d[te].mean():+.3f} ±{50*d[te].std()/te.sum()**.5:.3f})  学習 {a:+.3f}',flush=True)
if __name__=='__main__':
    B=dict(wt=4.,tau=.05,l2=.01,lr=3e-4,steps=300)
    cv('基準',**B); cv('l2 .1',**{**B,'l2':.1}); cv('l2 .001',**{**B,'l2':.001}); cv('重み1',**{**B,'wt':1.}); cv('τ.1',**{**B,'tau':.1}); cv('τ.02',**{**B,'tau':.02}); cv('半分のデータ',frac=.5,**B); cv('1/4',frac=.25,**B); cv('lr 1e-4',**{**B,'lr':1e-4})
