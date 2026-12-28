import re,glob,os,math,numpy as np,json
def games(R,n):
    p=f'{R}/{n}/log'
    if not os.path.exists(p): return []
    t=open(p,errors='replace').read(); S={g:(int(s),int(r)) for g,s,r in re.findall(r'対局開始 game=(\S+) seat=(\d) 相手=.*\((\d+)\)',t)}
    own=[int(x) for x in re.findall(r'rating=(\d+)',open(f'{R}/{n}/ratings').read())]
    out=[]
    for o,g in dict((g,(o,g)) for o,g in re.findall(r'\[1/1\] (\w+) vs .*?game=(\S+)',t)).values():
        if g in S: out.append((S[g][0],S[g][1],o=='win'))
    return out
def rep(lab,g):
    if len(g)<30: return
    s=np.array([x[0] for x in g],float); r=np.array([x[1] for x in g],float); y=np.array([x[2] for x in g],float)
    X=np.c_[np.ones(len(g)),-(s-.5)]; off=(1600-r)/400*math.log(10); t=np.zeros(2)
    for _ in range(30): p=1/(1+np.exp(-(X@t+off))); H=X.T@(X*(p*(1-p))[:,None]); t+=np.linalg.solve(H,X.T@(y-p))
    se=np.sqrt(np.diag(np.linalg.inv(H)))*400/math.log(10); t=t*400/math.log(10)
    f=lambda q:f'{int(y[s==q].sum())}-{int((1-y[s==q]).sum())}'
    print(f'{lab:46s} {len(g):4d} 先攻{f(0)} 後攻{f(1)} 強さ{1600+t[0]:.0f}±{se[0]:.0f} 先攻の得{t[1]:+.0f}±{se[1]:.0f}')
A=[]
for R in sorted(glob.glob('rv*'))+['rn','rv_nem']:
    if not os.path.isdir(R) or 'double9' in R: continue
    for n in('nm1','nm2','dr'):
        g=games(R,n); rep(R+'/'+n,g); A+=g
rep('全部',A)
ns=[]; 
for R in sorted(glob.glob('rv*')):
    if R in('rv_nm6_roll100','rv_nm6_roll200','rv') or not os.path.isdir(R) or 'double' in R: continue
    for n in('nm1','nm2'): ns+=games(R,n)
rep('先打ち以前の探索・方策だけ',ns)
