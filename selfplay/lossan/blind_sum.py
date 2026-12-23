# blind.py の結果をまとめる： blind_sum.py 出力.json…
import json,sys,collections,math
for f in sys.argv[1:]:
    R=[r for r in json.load(open(f)) if r]; E=[r for r in R if r[0]=='ERR']; R=[r for r in R if r[0]!='ERR']; g=collections.defaultdict(list); D=[]
    A=[r for r in R if r[0]=='old']; N=[r for r in R if r[0]=='new']; n=min(len(A),len(N))
    for a,b in zip(A,N):
        if a[1]==b[1]: D.append(b[2]-a[2]); g[a[1]].append(b[2]-a[2])
    m=sum(D)/len(D); print(f,len(D),'組 不具合あり%.3f 直した後%.3f 差%+.3f ±%.3f'%(sum(r[2] for r in A[:n])/n,sum(r[2] for r in N[:n])/n,m,math.sqrt(sum(sum(x-m for x in v)**2 for v in g.values()))/len(D)),'作り直せなかった手/局 %.1f'%(sum(r[3] for r in R)/len(R)),'失敗',len(E),E[:1])
