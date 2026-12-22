# 負け方の分析：こちらのターン開始時の体力・手札・盤面を、クラス別と勝敗別に比べる
import sys; from diag import *
X,M,g,cl,info=load(); y=M[:,1]; us=M[:,2]==1; n=len(info); last=int(sys.argv[1]) if len(sys.argv)>1 else 0
if last:
    o=sorted((i for i in range(n) if info[i][1]==5),key=lambda i:info[i][2])[-last:]; sel=np.isin(g,o)
else: sel=np.ones(len(g),bool)
r=collections.defaultdict(list)
for i in np.unique(g[sel]):
    k=(g==i)&us
    if k.any(): r[cl[k][0]].append(y[k][0]>0)
print({CLS[c]:f'{sum(v)}-{len(v)-sum(v)}' for c,v in sorted(r.items())})
for w in (1,-1):
    for a,b in ((0,4),(4,8),(8,12),(12,16),(16,30)):
        k=sel&us&(y==w)&(M[:,3]>a)&(M[:,3]<=b)
        if k.any(): print('勝ち' if w>0 else '負け',f'T{a+1}-{b}',k.sum(),'自体力%.1f 相手%.1f 手札%.1f 自盤面%.1f 相手盤面%.1f'%tuple(M[k][:,4:9].mean(0)))
