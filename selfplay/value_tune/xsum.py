# 種ごとの結果（2設定）をまとめる： xsum.py 種…
import json,math,sys,collections
a=[];b=[];ea=collections.Counter();eb=collections.Counter()
for s in sys.argv[1:]:
    try: cs,R=json.load(open(f'/home/user/loop/xd_{s}_1.json'))
    except Exception: continue
    a+=[x[0] for x in R[0::2]]; b+=[x[0] for x in R[1::2]]; ea.update(x[1] for x in R[0::2]); eb.update(x[1] for x in R[1::2])
d=[y-x for x,y in zip(a,b)]; n=len(d); m=sum(d)/n; print(cs,n,'元%d 新%d'%(sum(a),sum(b)),'差%+.3f ±%.3f'%(m,math.sqrt(sum((x-m)**2 for x in d))/n),sorted(ea.items()),sorted(eb.items()))
