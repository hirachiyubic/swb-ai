# gelu(x) = x/2 + g(x²)。g を多項式で近似する係数を作る
import numpy as np, math
X=5.0; T=X*X
x=np.linspace(1e-6,X,200001); t=x*x; g=np.array([0.5*a*math.erf(a/2**.5) for a in x])
# t で割って g/t を、g の誤差が小さくなるように合わせる（重み t）。反復で最大誤差を下げる
for n in (7,8,9,10,11):
    c=np.polynomial.chebyshev.Chebyshev.basis; u=2*t/T-1
    A=np.stack([np.cos(k*np.arccos(np.clip(u,-1,1))) for k in range(n)],1)*t[:,None]; w=np.ones(len(x))
    for _ in range(40):
        s=np.linalg.lstsq(A[::20]*w[::20,None],g[::20]*w[::20],rcond=None)[0]; e=np.abs(A@s-g); w*=(e/e.max()+.02)**.5; w/=w.mean()
    p=np.polynomial.Chebyshev(s,domain=[0,T]).convert(kind=np.polynomial.Polynomial).coef
    f=p.astype(np.float32); y=np.zeros_like(x,np.float32); tf=t.astype(np.float32)
    for a in f[::-1]: y=y*tf+a
    print(n,'max err',np.abs(y*tf-g).max())
    if n==10: open('gelu_poly.h','w').write('// fit_gelu.py で作った係数\n#define GELU_N %d\n#define GELU_X %.1ff\n#define GELU_T %.1ff\nstatic const float GP[GELU_N] = {%s};\n'%(n,X,T,', '.join('%.9ef'%a for a in f)))
