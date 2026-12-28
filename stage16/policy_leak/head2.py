from head import *
def fit(tr,wt,T,beta,lr,steps):
    m=copy.deepcopy(hd); opt=torch.optim.Adam(m.parameters(),lr=lr); w=torch.where(r0>.04,wt,1.); p0=torch.softmax((L/T).masked_fill(~ok,-1e9),1); gap=(top[:,None]-q).masked_fill(~ok,0)
    for s in range(steps):
        idx=tr[torch.randint(len(tr),(1024,))]; rows=torch.cat([torch.arange(st[i],st[i+1]) for i in idx.tolist()]); b=torch.repeat_interleave(torch.arange(1024),ok[idx].sum(1)); lp=torch.log_softmax((logits(m,G[idx],H[rows],b,I[1][rows],1024)/T).masked_fill(~ok[idx],-1e9),1)
        t=p0[idx]; kl=(t*(t.clamp(min=1e-9).log()-lp.clamp(min=-60))).masked_fill(~ok[idx],0).sum(1)
        loss=((lp.exp()*gap[idx]).sum(1)*w[idx]).mean()+beta*kl.mean()
        for z in opt.param_groups: z['lr']=lr*(1-.9*s/steps)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return logits(m,G,H,I[0],I[1],N)
import head; head.fit=fit
B=dict(wt=1.,T=3.,beta=.05,lr=1e-4,steps=300)
cv('基準',**B); cv('重み4',**{**B,'wt':4.}); cv('T1',**{**B,'T':1.}); cv('T8',**{**B,'T':8.}); cv('β.01',**{**B,'beta':.01}); cv('β.2',**{**B,'beta':.2}); cv('lr3e-4',**{**B,'lr':3e-4}); cv('半分',frac=.5,**B); cv('1/4',frac=.25,**B)
