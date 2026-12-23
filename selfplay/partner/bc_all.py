# 上位の手と勝敗を、方策（logits）と価値（value）に覚えさせる：  bc_all.py 出力名 元の名前 lr 周 教材.npz…   モデルは /home/user/models
import sys,numpy as np,torch,onnx,time
from onnx import numpy_helper as H
MD='/home/user/models/'; F=torch.nn.functional; torch.set_num_threads(4)
class P(torch.nn.Module):
    def __init__(s,path):
        super().__init__(); m=onnx.load(path); w={i.name:torch.tensor(H.to_array(i).copy()) for i in m.graph.initializer}
        s.a=torch.nn.Linear(*w['body.0.weight'].shape[::-1]); s.b=torch.nn.Linear(*w['body.2.weight'].shape[::-1]); s.p=torch.nn.Linear(w['policy.weight'].shape[1],112); s.v=torch.nn.Linear(w['value.weight'].shape[1],1)
        for l,n in ((s.a,'body.0'),(s.b,'body.2'),(s.p,'policy'),(s.v,'value')): l.weight.data=w[n+'.weight']; l.bias.data=w[n+'.bias']
    def forward(s,x,d=0.):
        h=F.dropout(torch.relu(s.a(x.float()/255)),d,s.training); h=F.dropout(torch.relu(s.b(h)),d,s.training); return s.p(h),torch.tanh(s.v(h)).squeeze(-1)
    def names(s): return {'body.0':s.a,'body.2':s.b,'policy':s.p,'value':s.v}
if __name__=='__main__':
    out,base,lr,ep=sys.argv[1:5]; lr,ep=float(lr),int(ep); Z=[np.load(f) for f in sys.argv[5:]]; X=np.concatenate([z['X'] for z in Z]); Y=np.concatenate([z['Y'] for z in Z]); base=MD+base+'.onnx'; torch.manual_seed(0)
    use=Y[:,8]>1; X,Y=X[use],Y[use]; te=Y[:,0]%20==0; O=torch.from_numpy(X[:,:1792]); K=torch.from_numpy(np.unpackbits(X[:,1792:],axis=1)).bool(); M,T=K[:,:112],K[:,112:]; W=torch.from_numpy(Y[:,5]).float()
    n=P(base); tr=np.where(~te)[0]; V=np.where(te)[0]
    def rep():
        n.eval(); L=[]; U=[]
        with torch.no_grad():
            for i in range(0,len(V),4096): j=torch.from_numpy(V[i:i+4096]); l,v=n(O[j]); L.append(l.masked_fill(~M[j],-1e9).argmax(1)); U.append(v)
        j=torch.from_numpy(V); ok=T[j,torch.cat(L)].numpy(); u=torch.cat(U); return '一致 '+' '.join('%d:%.3f'%(c,ok[Y[V,2]==c].mean()) for c in range(1,8))+' 全体%.3f 価値の二乗誤差%.3f'%(ok.mean(),F.mse_loss(u,W[j]).item())
    print(out,'学習',len(tr),'検証',len(V),rep(),flush=True); DR=float(__import__('os').environ.get('DROP','.1')); o=torch.optim.AdamW(n.parameters(),lr=lr,weight_decay=.02); B=1024; st=ep*(len(tr)//B); k=0; t=time.time()
    for e in range(ep):
        n.train(); p=torch.from_numpy(np.random.RandomState(e).permutation(tr))
        for i in range(0,len(p)-B+1,B):
            j=p[i:i+B]; l,v=n(O[j],DR); l=F.log_softmax(l.masked_fill(~M[j],-1e9),1); pl=-torch.logsumexp(l.masked_fill(~T[j],-1e9),1).mean(); loss=pl+.25*F.mse_loss(v,W[j])
            for q in o.param_groups: q['lr']=lr*(1-k/st)
            o.zero_grad(); loss.backward(); o.step(); k+=1
        print(' 周',e+1,'学習時の損失%.3f'%pl.item(),rep(),'%.0f秒'%(time.time()-t),flush=True)
    m=onnx.load(base); d={a+'.'+b:getattr(l,b) for a,l in n.names().items() for b in('weight','bias')}
    for i in m.graph.initializer:
        if i.name in d: i.CopyFrom(H.from_array(d[i.name].detach().numpy().astype(np.float32),i.name))
    onnx.save(m,MD+out+'.onnx')
