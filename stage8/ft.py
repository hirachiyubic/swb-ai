import sys; sys.path.insert(0,'/tmp/lad/tools')
from vt import *
import json,gzip,glob,functools
R={}
for p in glob.glob('/tmp/lad/g/*.gz'):
    z=json.loads(gzip.open(p,'rt').read()); R[int(z['gameId'][:8],16)]=(z['firstAgentRating'],z['secondAgentRating'],z['winnerSeat'])
rd=np.array([ (lambda r,w:(r[0]-r[1])*(1 if (r[2]==0)==bool(w) else -1)/400*np.log(10))(R[k],w) for k,w in zip(g,y)],np.float32)
name,lr,l2,ep,out=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),sys.argv[5]
headonly=len(sys.argv)>6
m,w0=load(MD+name+'.onnx'); w0['c']=J.array(.5); wt=np.where(own,1.,.4).astype(np.float32)
def loss(w,x,t,r,q,k):
    s=lg(w,x,k,.2)+w['c']*r; b=jnp_mean(q*(J.logaddexp(0.,s)-t*s)); return b+l2*sum(J.sum((w[a]-w0[a])**2) for a in w if a!='c')
jnp_mean=J.mean
@jax.jit
def step(w,mu,nu,i,x,t,r,q,k):
    G=jax.grad(loss)(w,x,t,r,q,k); 
    if headonly: G={a:(v if a[:5]=='value' or a=='c' else v*0) for a,v in G.items()}
    mu={a:.9*mu[a]+.1*G[a] for a in w}; nu={a:.999*nu[a]+.001*G[a]**2 for a in w}
    return {a:w[a]-(lr if a!='c' else 1e-2)*(mu[a]/(1-.9**i))/(J.sqrt(nu[a]/(1-.999**i))+1e-8) for a in w},mu,nu
tr=np.where(~te)[0] if out!='FULL' else np.arange(len(y)); rng=np.random.default_rng(0); w=w0; mu={a:v*0 for a,v in w.items()}; nu=dict(mu); i=0; key=jax.random.PRNGKey(0)
def rep(e):
    L=pred(w); La=L+float(w['c'])*rd; print(name,lr,l2,'ep',e,'c %.2f'%w['c'],'|',ev(L,te),'| 自ナ',ev(L,te&own),'| レート差込み',ev(La,te&own),flush=True)
rep(0)
for e in range(1,ep+1):
    P=rng.permutation(tr)
    for s in range(0,len(P)-255,256):
        b=P[s:s+256]; i+=1; key,k=jax.random.split(key); w,mu,nu=step(w,mu,nu,i,J.array(X[b],J.float32)/D,y[b],rd[b],wt[b],k)
    rep(e)
if out!='-':
    for t in m.graph.initializer:
        if t.name in w and t.name!='c': t.CopyFrom(H.from_array(np.asarray(w[t.name],np.float32),t.name))
    onnx.save(m,out)
