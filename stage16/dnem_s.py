import json,sys,collections
R=collections.defaultdict(dict)
for f in sys.argv[1:]:
    for l in open(f): c,sd,fi,w,t=json.loads(l); R[sd,fi][c]=(w,t)
cs=sorted({c for v in R.values() for c in v}); F=[v for v in R.values() if len(v)==len(cs) and all(x[0] is not None for x in v.values())]; n=len(F)
for c in cs: p=sum(v[c][0] for v in F)/max(n,1); print(c,n,f'{p:.1%} ±{(p*(1-p)/max(n,1))**.5:.1%}','秒',round(sum(v[c][1] for v in F)/max(n,1),1))
if len(cs)>1 and n: d=[v[cs[-1]][0]-v[cs[0]][0] for v in F]; print(cs[-1],'-',cs[0],f'{sum(d)/n:+.1%} ±{(sum(x*x for x in d)**.5)/n:.1%}')
