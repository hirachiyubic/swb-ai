# ランダムに残した対局から「この札を残すと勝率がどれだけ変わるか」を推定（席×クラス。全体へ縮める）
import json,sys,numpy as np,collections,pickle,sim2
C=list(sim2.DECK); IX={c:i for i,c in enumerate(C)}; CO={x['card_id']:x['cost'] for x in json.load(open(sim2.BUN))['cards'] if x['card_id'] in sim2.DECK}
NC=len(C)
def feats(H,K,s,c):
    # H:手札 K:残す札 s:席(1=後) c:クラス
    n=collections.Counter(K); f={}
    def a(k,v=1.):
        f[('a',)+k]=f.get(('a',)+k,0)+v; f[('s',s)+k]=v; f[('c',c)+k]=v; f[('cs',c,s)+k]=v
    for x,m in n.items():
        a((x,1)); 
        if m>1: a((x,2),m-1)
    ch=sum(1 for x in K if CO[x]<=3); hv=len(K)-ch
    if ch>=2: a(('ch2',))
    if ch>=3: a(('ch3',))
    if hv>=1 and ch==0: a(('hv0',))
    if hv>=2: a(('hv2',),hv-1)
    return f
PR={'a':1.,'s':.5,'c':.5,'cs':.35}   # 事前のばらつき（相対）
def load(fs):
    D=[]
    for f in fs:
        for s,(H,first,cid,ks),res in json.load(open(f))['rows']:
            for k in {tuple(k) for k in ks}:
                if str(list(k)) in res: D.append((H,[c for c,q in zip(H,k) if q],int(first!=0),cid,res[str(list(k))]))
    return D
def design(D,V=None):
    fs=[]
    for H,K,s,c,y in D:
        f=feats(H,K,s,c)
        hc=collections.Counter(H)   # 手札そのものの良さ（残す判断とは別）
        for x,m in hc.items(): f[('h',x)]=m
        f[('b',c,s)]=1.; fs.append(f)
    if V is None: V={k:i for i,k in enumerate(sorted({k for f in fs for k in f},key=str))}
    X=np.zeros((len(D),len(V)),np.float32)
    for i,f in enumerate(fs):
        for k,x in f.items():
            if k in V: X[i,V[k]]=x
    return X,V
def fit(D,tau=.03):
    X,V=design(D); y=np.array([d[4] for d in D]); mu=y.mean(); lam=np.array([.25/(tau*PR.get(k[0],2 if k[0]=='b' else 1))**2 for k in V]); A=(X.T@X).astype(float)+np.diag(lam); inv=np.linalg.inv(A); w=inv@(X.T@(y-mu)); return dict(V=V,w=w,mu=mu,se=np.sqrt(.25*np.diag(inv)))
def val(M,H,K,s,c): return sum(M['w'][M['V'][k]]*v for k,v in feats(H,K,s,c).items() if k in M['V'])
def best(M,H,s,c):
    b=None
    for m in range(16):
        k=[m>>i&1 for i in range(4)]; v=val(M,H,[x for x,q in zip(H,k) if q],s,c)
        if b is None or v>b[0]: b=(v,k)
    return b[1]
if __name__=='__main__':
    D=load(sys.argv[1:]); print(len(D),'局 勝率%.3f'%np.mean([d[4] for d in D])); M=fit(D); pickle.dump(M,open('xfit.pkl','wb'))
    from nm import NM
    for c in C: 
        g=lambda k:(100*M['w'][M['V'][k]],100*M['se'][M['V'][k]]) if k in M['V'] else (0,0)
        print('%-7s 全%+.1f±%.1f 後の差%+.1f 2枚目%+.1f |'%((NM[str(c)],)+g(('a',c,1))+(2*g(('s',1,c,1))[0],g(('a',c,2))[0])),' '.join('%s%+.1f'%(sim2.CLN[o-1][:2],val(M,[],[c],0,o)*100) for o in range(1,8)),'| 後',' '.join('%+.1f'%(val(M,[],[c],1,o)*100) for o in range(1,8)))
    for k in ('ch2','ch3','hv0','hv2'): print(k,'%.1f'%(100*M['w'][M['V'][('a',k)]]))
