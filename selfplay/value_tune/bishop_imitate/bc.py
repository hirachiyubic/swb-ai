# bc.py 出力 元 lr wd drop ep [all]：上位の一手を方策（logits）に覚えさせる
import sys,numpy as np,torch,onnx,time,copy
from onnx import numpy_helper as H
MD='/home/user/models/'; F=torch.nn.functional; torch.set_num_threads(4)
z=np.load('pd.npz'); A=torch.tensor(z['X']); Y=z['Y']; X=A[:,:1792];M=A[:,1792:1904].bool();T=A[:,1904:].bool()
class P(torch.nn.Module):
    def __init__(s,path):
        super().__init__(); m=onnx.load(path); w={i.name:torch.tensor(H.to_array(i).copy()) for i in m.graph.initializer}; s.div=float(H.to_array(m.graph.node[0].attribute[0].t))
        s.a=torch.nn.Linear(1792,2048);s.b=torch.nn.Linear(2048,1024);s.p=torch.nn.Linear(1024,112)
        for l,n in ((s.a,'body.0'),(s.b,'body.2'),(s.p,'policy')): l.weight.data=w[n+'.weight'];l.bias.data=w[n+'.bias']
    def forward(s,x,d=0.):
        h=F.dropout(torch.relu(s.a(x.float()/s.div)),d,s.training); return s.p(F.dropout(torch.relu(s.b(h)),d,s.training))
def lp(n,i,d=0.): return F.log_softmax(n(X[i],d).masked_fill(~M[i],-1e9),1)
def rep(n,I):
    n.eval()
    with torch.no_grad(): L=torch.cat([lp(n,I[i:i+4096]) for i in range(0,len(I),4096)])
    t=T[I]; return '一致 %.1f%% nll %.3f'%(100*t[torch.arange(len(I)),L.argmax(1)].float().mean(),-torch.logsumexp(L.masked_fill(~t,-1e9),1).mean())
if __name__=='__main__':
    out,base,lr,wd,dr,ep=sys.argv[1:7]; lr,wd,dr=map(float,(lr,wd,dr)); ep=int(ep); base=MD+base+'.onnx'; torch.manual_seed(int(sys.argv[8]) if len(sys.argv)>8 else 0)
    import os; te=Y[:,0]%8==0; Q=Y[:,4]>=float(os.environ.get('MINR',0)); I=np.where((~te|('all' in sys.argv))&Q)[0]; V=torch.tensor(np.where(te&(Y[:,4]>=1850))[0]); n=P(base); print(out,len(I),len(V),'元',rep(n,V),flush=True)
    o=torch.optim.AdamW(n.parameters(),lr=lr,weight_decay=wd); B=512; st=ep*(len(I)//B); k=0; t=time.time()
    for e in range(ep):
        n.train(); p=torch.tensor(np.random.RandomState(e).permutation(I))
        for i in range(0,len(p)-B+1,B):
            j=p[i:i+B]; l=-torch.logsumexp(lp(n,j,dr).masked_fill(~T[j],-1e9),1).mean()
            for q in o.param_groups: q['lr']=lr*(1-k/st)
            o.zero_grad(); l.backward(); o.step(); k+=1
        print(' ep',e+1,'学習 %.3f'%l.item(),rep(n,V),'%.0f秒'%(time.time()-t),flush=True)
    m=onnx.load(base); d={'body.0.weight':n.a.weight,'body.0.bias':n.a.bias,'body.2.weight':n.b.weight,'body.2.bias':n.b.bias,'policy.weight':n.p.weight,'policy.bias':n.p.bias}
    for i in m.graph.initializer:
        if i.name in d: i.CopyFrom(H.from_array(d[i.name].detach().numpy().astype(np.float32),i.name))
    onnx.save(m,MD+out+'.onnx')
