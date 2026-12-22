# 上位の手をまねる方策（特化学習u88114から）。検証は対局単位で2割
import sys; sys.path.insert(0,'/tmp/lad/tools')
import numpy as np,jax,jax.numpy as J,onnx,time
from onnx import numpy_helper as H
MD='/mnt/project-files/models/'
Z=np.load('/tmp/lad/pd.npz'); A=Z['X'];Y=Z['Y']; X=A[:,:1792];M=A[:,1792:1904];T=A[:,1904:]; te=Y[:,0]%5==0; nt=M.sum(1)>1
m=onnx.load(MD+sys.argv[1]+'.onnx'); W0={i.name:J.array(H.to_array(i)) for i in m.graph.initializer if i.name.split('.')[0] in('body','policy')}
lr,l2,ep=float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4])
def lg(w,x,k=None):
    h=jax.nn.relu(x@w['body.0.weight'].T+w['body.0.bias']); h=jax.nn.relu(h@w['body.2.weight'].T+w['body.2.bias'])
    if k is not None: h=h*jax.random.bernoulli(k,.7,h.shape)/.7
    return h@w['policy.weight'].T+w['policy.bias']
def lp(w,x,mk,k=None): return jax.nn.log_softmax(J.where(mk>0,lg(w,x,k),-1e9))
def loss(w,x,mk,t,k): return -J.mean(jax.nn.logsumexp(J.where(t>0,lp(w,x,mk,k),-1e9),1))+l2*sum(J.sum((w[a]-W0[a])**2) for a in w)
@jax.jit
def step(w,mu,nu,i,x,mk,t,k):
    G=jax.grad(loss)(w,x,mk,t,k); mu={a:.9*mu[a]+.1*G[a] for a in w}; nu={a:.999*nu[a]+.001*G[a]**2 for a in w}
    return {a:w[a]-lr*(mu[a]/(1-.9**i))/(J.sqrt(nu[a]/(1-.999**i))+1e-8) for a in w},mu,nu
P=jax.jit(lp); f=lambda b:(J.array(X[b],J.float32)/255,J.array(M[b]),J.array(T[b]))
def rep(w,e):
    I=np.where(te&nt)[0]; h=[];n=[]
    for s in range(0,len(I),2048):
        x,mk,t=f(I[s:s+2048]); L=np.asarray(P(w,x,mk)); h.append(T[I[s:s+2048],:][np.arange(len(L)),L.argmax(1)]); n.append((np.exp(L)*(T[I[s:s+2048]]>0)).sum(1))
    h=np.concatenate(h);n=np.concatenate(n); print(sys.argv[1:4],'ep',e,'検証%d 次の手一致 %.1f%% nll %.3f'%(len(I),100*h.mean(),-np.log(n+1e-9).mean()),flush=True)
if __name__=='__main__':
    print(X.shape); rng=np.random.default_rng(0); w=W0; mu={a:v*0 for a,v in w.items()}; nu=dict(mu); i=0; key=jax.random.PRNGKey(0); rep(w,0); tr=np.where(~te&nt)[0]
    for e in range(1,ep+1):
        p=rng.permutation(tr)
        for s in range(0,len(p)-255,256): i+=1; key,k=jax.random.split(key); w,mu,nu=step(w,mu,nu,i,*f(p[s:s+256]),k)
        rep(w,e)
    if len(sys.argv)>5:
        for t in m.graph.initializer:
            if t.name in w: t.CopyFrom(H.from_array(np.asarray(w[t.name],np.float32),t.name))
        onnx.save(m,sys.argv[5])
