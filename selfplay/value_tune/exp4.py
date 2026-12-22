# exp4.py 出力 元 lr ep λ葉 μ順位 [eval] ：勝敗＋葉の並びの維持＋上手い人の1ターンを他の打ち方より高く評価させる
from exp3 import *
def fit4(X,y,w,Lv,R,lr,ep,lam,mu,base,seed=0,B=256,K=16,KR=48,tau=4.):
    torch.manual_seed(seed); n=Net(base); t0=Net(BASE); o=torch.optim.Adam(n.parameters(),lr=lr); N=len(X); st=ep*((N+B-1)//B); k=0
    XT=torch.tensor(X); yt=torch.tensor((y+1)/2).float(); wt=torch.tensor(w).float(); LT=torch.tensor(Lv); RT=torch.tensor(R)
    with torch.no_grad(): V0=torch.cat([torch.tanh(t0(LT[i:i+128].reshape(-1,1792).float())).reshape(-1,16) for i in range(0,len(LT),128)])
    V0=V0-V0.mean(1,keepdim=True)
    for e in range(ep):
        pm=torch.randperm(N)
        for i in range(0,N,B):
            j=pm[i:i+B]; l=(torch.nn.functional.binary_cross_entropy_with_logits(2*n(XT[j].float()),yt[j],reduction='none')*wt[j]).mean()
            q=torch.randint(len(LT),(K,)); v=torch.tanh(n(LT[q].reshape(-1,1792).float())).reshape(-1,16); v=v-v.mean(1,keepdim=True); l=l+lam*((v-V0[q])**2).mean()
            if mu: q=torch.randint(len(RT),(KR,)); s=-tau*torch.tanh(n(RT[q].reshape(-1,1792).float())).reshape(KR,-1); l=l+mu*torch.nn.functional.cross_entropy(s,torch.zeros(KR,dtype=torch.long))
            for p in o.param_groups: p['lr']=lr*(1-k/st)
            o.zero_grad(); l.backward(); o.step(); k+=1
    return n
def rk(n,R):
    v=-np.tanh(pred(n,R.reshape(-1,1792))).reshape(len(R),-1); d=v[:,:1]-v[:,1:]; ok=(R[:,1:]!=R[:,:1]).any(2)
    return '1位%.3f 対探索%.3f 対混ぜ%.3f 対ランダム%.3f'%((v.argmax(1)==0).mean(),(d>0)[:,:2][ok[:,:2]].mean(),(d>0)[:,2:5][ok[:,2:5]].mean(),(d>0)[:,5][ok[:,5]].mean())
if __name__=='__main__':
    Lv=np.load('/home/user/loop/leaves.npy'); cut=len(Lv)*9//10; z=np.load(os.environ.get('RANK','/home/user/loop/rank.npz')); R=z['x']; gr=z['g']; te=gr%5==0
    out,b,lr,ep,lam,mu=sys.argv[1:7]; base={'F':BASE,'A':'/home/user/models/fc_allclass_v1.onnx'}.get(b,b); ev='eval' in sys.argv; OW=float(os.environ.get('OWN','3'))
    X,M,g,cl,_=load(os.environ.get('OWND','data')); X2,M2,g2,_,_=load(os.environ.get('PUBD','pubdata'),'pub'); y=M[:,1]; ho=np.random.RandomState(3).rand(g.max()+1)[g]<.2 if ev else np.zeros(len(y),bool)
    if ev and mu=='0': print('元のまま 順位',len(R),rk(Net(BASE),R[te]),flush=True)
    n=fit4(np.concatenate([X[~ho],X2]),np.concatenate([y[~ho],M2[:,1]]),np.concatenate([W(g)[~ho]*OW,W(g2)]),Lv[:cut],R[~te] if ev else R,float(lr),int(ep),float(lam),float(mu),base)
    if ev: print(sys.argv[3:],'取り分け',['%.4f'%v for v in met(pred(n,X[ho]),y[ho],cl[ho],M[ho])],'順位',rk(n,R[te]),'葉 相関%.3f 幅%.3f→%.3f'%leafcorr(n,Lv[cut:]),flush=True)
    save(n,base,out)
