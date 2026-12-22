# xs3.py 種…：ALTの結果を、最初の設定との差でまとめる
import json,math,sys
A=None
for s in sys.argv[1:]:
    try: cs,R=json.load(open(f'/home/user/loop/xd_{s}_A.json'))
    except Exception: continue
    k=len(cs); A=A or [[] for _ in cs]
    for i in range(k): A[i]+=[x[0] for x in R[i::k]]
print(cs[0],sum(A[0]),len(A[0]))
for i in range(1,len(A)):
    d=[y-x for x,y in zip(A[0],A[i])]; n=len(d); m=sum(d)/n; print(cs[i],sum(A[i]),'差%+.3f ±%.3f'%(m,math.sqrt(sum((x-m)**2 for x in d))/n))
