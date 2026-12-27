import json,glob,numpy as np
X=[json.loads(l) for f in glob.glob('r*.jsonl') for l in open(f)]
def se(x): return np.std(x)/max(1,len(x))**.5
C=[x for x in X if x[0]=='cut']
def row(n,L):
    if len(L)<40: return
    p=np.array([(x[7]-x[8])/2 for x in L])*100; r=np.array([(x[9]-x[10])/2 for x in L])*100
    print(f'{n:28s} n={len(L):6d} 見積もり{p.mean():6.1f} 実際{r.mean():6.1f}±{se(r):.1f} 差{(p-r).mean():6.1f}±{se(p-r):.1f} | 元の形勢の偏り{np.mean([(x[7]-x[9])/2*100 for x in L]):5.1f} 減らした側{np.mean([(x[8]-x[10])/2*100 for x in L]):5.1f}')
row('all',C)
for p in(0,1):
  row(['自分の番','相手の番'][p],[x for x in C if x[4]==p])
  for s in(1,2): row(f' p{p} sep{s}',[x for x in C if x[4]==p and x[5]==s])
  for a,b in((6,9),(10,11),(12,13),(14,15),(16,19),(20,99)):
    for s in (1,2): row(f' p{p} t{a}-{b} sep{s}',[x for x in C if x[4]==p and a<=x[3]<=b and x[5]==s])
for q in(0,1): row(f'seat{q}',[x for x in C if x[2]==q])
print('--- 自然な局面の較正（勝率ポイント：形勢−結果）')
K=[x for x in X if x[0]=='cal']
for p in(0,1):
  for a,b in((6,11),(12,13),(14,17),(18,99)):
    for s in(0,1,2):
      e=[(x[7]-x[8])/2*100 for x in K if x[4]==p and a<=x[3]<=b and x[5]==s]
      if len(e)>100: print(p,a,b,'sep',s,len(e),f'{np.mean(e):.1f}±{se(e):.1f}')
