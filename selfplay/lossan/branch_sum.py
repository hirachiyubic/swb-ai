# branch.py の結果をまとめる： branch_sum.py 出力.json…
import json,sys,collections,math
T=collections.defaultdict(list); N=collections.Counter()
for f in sys.argv[1:]:
    for c,g,u,a,b in json.load(open(f)): N[c]+=1; T[c]+=[(g,a,b)] if u else []
for c in sorted(N):
    x=T[c]; n=len(x)
    if n<2: print(c,N[c],n); continue
    # 同じ対局からの組は独立でないので、対局ごとの和でばらつきを出す
    g=collections.defaultdict(list); m=sum(b-a for _,a,b in x)/n
    for i,a,b in x: g[i].append(b-a-m)
    print(c,'組',N[c],'使った',n,'そのまま%.3f 禁止%.3f 差%+.3f ±%.3f'%(sum(a for _,a,_ in x)/n,sum(b for _,_,b in x)/n,m,math.sqrt(sum(sum(v)**2 for v in g.values()))/n))
