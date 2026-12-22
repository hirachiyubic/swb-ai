# tr.py 出力 元 組1,組2.. lr ep τ λ維持 β勝敗 [all]：上位の終わり方を今のAIの終わり方より高く評価させる
import sys,numpy as np,torch,onnx,time
from onnx import numpy_helper as H
MD='/home/user/models/'
class Net(torch.nn.Module):
    def __init__(s,path):
        super().__init__(); m=onnx.load(path); w={i.name:torch.tensor(H.to_array(i).copy()) for i in m.graph.initializer}; s.div=float(H.to_array(m.graph.node[0].attribute[0].t))
        s.a=torch.nn.Linear(1792,2048);s.b=torch.nn.Linear(2048,1024);s.v=torch.nn.Linear(1024,1)
        for l,n in ((s.a,'body.0'),(s.b,'body.2'),(s.v,'value')): l.weight.data=w[n+'.weight'];l.bias.data=w[n+'.bias']
    def forward(s,x,drop=0.):
        h=torch.relu(s.a(x.float()/s.div)); h=torch.nn.functional.dropout(h,drop,s.training); h=torch.relu(s.b(h)); return s.v(h).squeeze(-1)
def save(n,base,out):
    m=onnx.load(base); d={'body.0.weight':n.a.weight,'body.0.bias':n.a.bias,'body.2.weight':n.b.weight,'body.2.bias':n.b.bias,'value.weight':n.v.weight,'value.bias':n.v.bias}
    for i in m.graph.initializer:
        if i.name in d: i.CopyFrom(H.from_array(d[i.name].detach().numpy().astype(np.float32),i.name))
    onnx.save(m,out)
BK=[8,9,12,13,14,15,16,17,18,21,22]+list(range(272,512))
def load(fs):
    E1,A1,E2,A2,G,WN=[],[],[],[],[],[]
    for f in fs:
        z=np.load(f); a,b,y=z['x1'],z['x2'],z['y']
        for k in range(1,a.shape[1]):
            for w in range(a.shape[2]): E1.append(a[:,0,w]);A1.append(a[:,k,w]);E2.append(b[:,0,w]);A2.append(b[:,k,w]);G.append(y[:,0]);WN.append(y[:,3])
    return [torch.tensor(np.concatenate(q)) for q in (E1,A1,E2,A2)]+[np.concatenate(G),torch.tensor(np.concatenate(WN)).float()]
def ev(n,D,I):
    E1,A1,E2,A2=D[:4]; n.eval()
    with torch.no_grad():
        q=lambda X: torch.cat([torch.tanh(n(X[I[i:i+1024]])) for i in range(0,len(I),1024)])
        d1=q(A1)-q(E1); d2=q(E2)-q(A2); m1=D[6][I]; m2=m1&E2[I].bool().any(1)&A2[I].bool().any(1)
    return '相手視点 %.3f 自分視点 %.3f 差の平均 %.3f/%.3f'%((d1[m1]>0).float().mean(),(d2[m2]>0).float().mean(),d1[m1].mean(),d2[m2].mean())
if __name__=='__main__':
    out,base,ps,lr,ep,tau,lam,bet=sys.argv[1:9]; base=MD+base+'.onnx'; lr,tau,lam,bet=map(float,(lr,tau,lam,bet)); ep=int(ep); torch.manual_seed(0); torch.set_num_threads(4)
    D=load(ps.split(',')); E1,A1,E2,A2,G,WN=D; D.append((E1[:,BK]!=A1[:,BK]).any(1)); NE=D[6]; te=G%6==0; I=np.where(~te)[0] if 'all' not in sys.argv else np.arange(len(G)); T=np.where(te)[0]; F=torch.nn.functional
    n=Net(base); t0=Net(base); t0.eval(); B0='元 '+ev(n,D,T); print('組',len(I),'検証',len(T),B0,flush=True); o=torch.optim.Adam(n.parameters(),lr=lr); st=ep*(len(I)//128); k=0
    for e in range(ep):
        n.train(); p=np.random.RandomState(e).permutation(I)
        for i in range(0,len(p)-127,128):
            j=p[i:i+128]; X=torch.cat([E1[j],A1[j],E2[j],A2[j]]); z=n(X,.1); v=torch.tanh(z); a,b,c,d=v.chunk(4)
            m1=NE[j].float(); ok2=E2[j].bool().any(1)&A2[j].bool().any(1); m2=(NE[j]&ok2).float()
            l=(F.softplus(-tau*(b-a))*m1).mean()+(F.softplus(-tau*(c-d))*m2).mean()
            with torch.no_grad(): v0=torch.tanh(t0(X))
            l=l+lam*((v-v0)**2).mean()
            if bet: ze=z.chunk(4); w=WN[j]; l=l+bet*(F.binary_cross_entropy_with_logits(-2*ze[0],w)+(F.binary_cross_entropy_with_logits(2*ze[2],w,reduction='none')*ok2.float()).mean())
            for q in o.param_groups: q['lr']=lr*(1-k/st)
            o.zero_grad(); l.backward(); o.step(); k+=1
        print(' ep',e+1,ev(n,D,T),flush=True)
    save(n,base,MD+out+'.onnx')
