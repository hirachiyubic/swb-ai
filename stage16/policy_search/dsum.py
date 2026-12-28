import json,glob,sys
R=[json.loads(l) for f in glob.glob(sys.argv[1]+'.?.jsonl') for l in open(f)]; R=[r for r in R if r['win'] is not None]
for nm,f in (('全体',lambda r:1),('A先攻',lambda r:r['first']),('A後攻',lambda r:not r['first']),('Aがナイトメア',lambda r:r['A']==0),('Bがナイトメア',lambda r:r['A']==1)):
    x=[r['win'] for r in R if f(r)]; n=len(x); p=sum(x)/max(n,1); print(nm,n,f"{sum(x)}勝 {p:.1%} ±{(p*(1-p)/max(n,1))**.5:.1%}",end=' | ')
print()
