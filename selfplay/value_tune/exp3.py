# exp3.py 出力 元 lr ep λ [元の並びを守る先生=元] ：勝敗への当てはめ＋葉の組の中での差を元のモデルの差に寄せる
from export import *
def W(g): w=1/np.bincount(g)[g]; return w/w.mean()
def fit3(X,y,w,Lv,lr,ep,lam,base,seed=0,B=256,K=16):
    torch.manual_seed(seed); n=Net(base); t0=Net(BASE); o=torch.optim.Adam(n.parameters(),lr=lr); N=len(X); st=ep*((N+B-1)//B); k=0
    XT=torch.tensor(X); yt=torch.tensor((y+1)/2).float(); wt=torch.tensor(w).float(); LT=torch.tensor(Lv)
    with torch.no_grad(): V0=torch.cat([torch.tanh(t0(LT[i:i+128].reshape(-1,1792).float())).reshape(-1,16) for i in range(0,len(LT),128)])
    V0=V0-V0.mean(1,keepdim=True)
    for e in range(ep):
        pm=torch.randperm(N)
        for i in range(0,N,B):
            j=pm[i:i+B]; l=(torch.nn.functional.binary_cross_entropy_with_logits(2*n(XT[j].float()),yt[j],reduction='none')*wt[j]).mean()
            q=torch.randint(len(LT),(K,)); v=torch.tanh(n(LT[q].reshape(-1,1792).float())).reshape(-1,16); v=v-v.mean(1,keepdim=True)
            l=l+lam*((v-V0[q])**2).mean()
            for p in o.param_groups: p['lr']=lr*(1-k/st)
            o.zero_grad(); l.backward(); o.step(); k+=1
    return n
def leafcorr(n,Lv):
    t0=Net(BASE); f=lambda m: np.tanh(pred(m,Lv.reshape(-1,1792))).reshape(-1,16)
    a=f(t0);b=f(n); a=a-a.mean(1,keepdims=True);b=b-b.mean(1,keepdims=True)
    return (a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()), a.std(), b.std()
if __name__=='__main__':
    Lv=np.load('/home/user/loop/leaves.npy'); cut=len(Lv)*9//10
    if sys.argv[1]=='corr':
        for p in sys.argv[2:]: print(os.path.basename(p),'葉の組内 相関%.3f 幅 元%.3f 調整%.3f'%leafcorr(Net(p),Lv[cut:]))
        sys.exit()
    out,b,lr,ep,lam=sys.argv[1:6]; base={'F':BASE,'A':'/home/user/models/fc_allclass_v1.onnx'}.get(b,b)
    X,M,g,cl,_=load(); X2,M2,g2,cl2,_=load('pubdata','pub'); y=M[:,1]
    HW=float(os.environ.get('HARD','1'))  # 苦手クラスとの試合の重み
    hard=lambda c: np.where(np.isin(c,['3','6','7']),HW,1.0)
    ho=np.random.RandomState(3).rand(g.max()+1)[g]<.2 if 'eval' in sys.argv else np.zeros(len(y),bool)
    n=fit3(np.concatenate([X[~ho],X2]),np.concatenate([y[~ho],M2[:,1]]),np.concatenate([(W(g)*hard(cl)*float(os.environ.get('OWN','1')))[~ho],W(g2)*hard(cl2)]),Lv[:cut],float(lr),int(ep),float(lam),base)
    if ho.any():
        z=pred(n,X[ho]); yy=y[ho]; print('  クラス別logloss',{CLS[c]:round(float(np.log1p(np.exp(-2*z*yy))[cl[ho]==c].mean()),3) for c in '1234567'})
        print(sys.argv[1:],'取り分け',['%.4f'%v for v in met(pred(n,X[ho]),y[ho],cl[ho],M[ho])],'葉 相関%.3f 幅%.3f→%.3f'%leafcorr(n,Lv[cut:]),flush=True)
    save(n,base,out)
