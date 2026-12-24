# 打った結果の、モデルの見立てからのずれを、分かりやすい量（超進化の残り、エクストラPPなど）で説明できるか
import glob,pickle,sys,numpy as np,torch,onnxruntime as ort
bd=lambda X,s: X[:,272+80*s:352+80*s].reshape(-1,5,16)
def F(X):
    X=X.astype(float); b=X[:,30].astype(int); 
    return np.stack([X[:,17],X[:,18],(b>>6)&1,X[:,22],X[:,9]/5,X[:,8]/5,X[:,59],X[:,24]/5],1)
NM=['進化残り','超進化残り','エクストラPP残り','手札','自分体力/5','相手体力/5','紋章','墓場/5']
def go(n,extra=None):
    A=[x for f in sorted(glob.glob(f'ro/{n}*.pkl')) for x in pickle.load(open(f,'rb'))]; Y=[];Z=[];G=[];VV=[]
    for i,a in enumerate(A):
        t=a[2].mean(1); f=np.concatenate([a[1][:,None],F(a[0])],1); Y.append(t-t.mean()); Z.append(f-f.mean(0)); G+=[a[3]]*len(t)
    Y=np.concatenate(Y);Z=np.concatenate(Z);G=np.array(G); w=np.linalg.lstsq(Z,Y,rcond=None)[0]; u,ix=np.unique(G,return_inverse=True); r=np.random.RandomState(0); B=[]
    S=[Z[ix==k] for k in range(len(u))]; Q=[(s.T@s,s.T@Y[ix==k]) for k,s in enumerate(S)]; q0=np.stack([a for a,_ in Q]); q1=np.stack([b for _,b in Q])
    for _ in range(300): j=r.randint(0,len(u),len(u)); B.append(np.linalg.solve(q0[j].sum(0)+1e-6*np.eye(9),q1[j].sum(0)))
    se=np.std(B,0); print(n,len(A),'モデルの見立ての係数%.2f±%.2f'%(w[0],se[0]),' '.join(f'{m}{a:+.3f}±{s:.3f}' for m,a,s in zip(NM,w[1:],se[1:])),flush=True)
    # 上位に寄せた補正で選んだ手の値
    V={m:ort.InferenceSession(f'/home/user/models/{m}.onnx') for m in extra}; g=[]
    for a in A:
        t=a[2].mean(1); g.append([t[np.argmax(-s.run(['value'],{'obs':a[0].astype(np.float32)})[0])]-t.mean() for s in V.values()])
    g=np.array(g); print('  選んだ手の値',dict(zip(V,g.mean(0).round(4))),'元との差',(g-g[:,:1]).mean(0).round(4),'±',((g-g[:,:1]).std(0)/len(g)**.5).round(4),flush=True)
if __name__=='__main__': go(sys.argv[1],['ens2'])
