# bx.py 出力 元 lr ep λ葉 μ順位 自分の重み [eval] ：自分＋公開の試合で調整（evalは局ごとに2割を取り分け）
from exp4 import *
def pool():
    P=[load('pubdata','pub')+(1.,)]
    if glob.glob('/home/user/loopb/data/*.npz'): P.append(load()+(float(sys.argv[7]),))
    X=np.concatenate([p[0] for p in P]);M=np.concatenate([p[1] for p in P]);cl=np.concatenate([p[3] for p in P]);w=np.concatenate([W(p[2])*p[5] for p in P]);o=0;g=[]
    for p in P: g.append(p[2]+o); o+=p[2].max()+1
    return X,M,np.concatenate(g),cl,w
if __name__=='__main__':
    out,b,lr,ep,lam,mu=sys.argv[1:7]; ev='eval' in sys.argv; base={'B':BASE,'A':'/home/user/models/fc_allclass_v1.onnx'}.get(b,b)
    Lv=np.load('/home/user/loopb/leaves.npy'); cut=len(Lv)*9//10; X,M,g,cl,w=pool(); y=M[:,1]
    w=w*np.where(cl=='1',float(os.environ.get('ELF',1)),1)
    ho=np.random.RandomState(3).rand(g.max()+1)[g]<.2 if ev else np.zeros(len(y),bool)
    if os.path.exists('/home/user/loopb/rank.npz'): z=np.load('/home/user/loopb/rank.npz'); R=z['x']; te=z['g']%5==0
    else: R=X[:14].reshape(2,7,-1); te=np.array([False,True]); assert float(mu)==0
    e=os.environ.get('RANK2')
    if e: z=np.load(e); q=int(os.environ.get('RANK2X',2)); t2=z['g']%5==0; R2=z['x']; R=np.concatenate([R]+[R2[~t2]]*q+[R2[t2]]); te=np.concatenate([te,np.zeros((~t2).sum()*q,bool),np.ones(t2.sum(),bool)])
    if ev and 'base' in sys.argv:
        z0=pred(Net(BASE),X[ho]); print('元',['%.4f'%v for v in met(z0,y[ho],cl[ho],M[ho])],rk(Net(BASE),R[te]))
        s=np.where(M[ho][:,2]==1,1,-1)
        for c in '1234567':
            k=cl[ho]==c
            if k.sum()>50: print('  対',CLS[c],k.sum(),'予測%.2f 結果%.2f'%((np.tanh(z0)*s)[k].mean(),(y[ho]*s)[k].mean()))
    n=fit4(X[~ho],y[~ho],w[~ho],Lv[:cut],R[~te] if ev else R,float(lr),int(ep),float(lam),float(mu),base)
    if ev: print(sys.argv[2:7],['%.4f'%v for v in met(pred(n,X[ho]),y[ho],cl[ho],M[ho])],rk(n,R[te]),'葉 相関%.3f 幅%.3f→%.3f'%leafcorr(n,Lv[cut:]),flush=True)
    save(n,base,out); print(out,'局',g.max()+1)
