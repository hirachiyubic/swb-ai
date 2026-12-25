import json,sys,collections
W=collections.defaultdict(lambda:[0,0]); C=['エルフ','ロイヤル','ウィッチ','ドラゴン','ナイトメア','ビショップ','ネメシス']
for f in sys.argv[2:]:
    J=json.load(open(f)); U=J['decks']
    for n,m,o,se,r in J['rows']:
        for k in((m,'a'),(m,se),(m,U[o]['class_name'])): W[k][0]+=r; W[k][1]+=1
p=lambda k:W[k][0]/W[k][1] if W[k][1] else float('nan')
ms=sorted({m for m,k in W if k=='a'},key=lambda m:-p((m,'a')))
cnt=collections.Counter()
for m in ms:
    d=U[m]; cnt[d['class_name']]+=1
    if cnt[d['class_name']]<=int(sys.argv[1]): print(f"{m:3d} {p((m,'a')):.3f}±{(p((m,'a'))*(1-p((m,'a')))/W[(m,'a')][1])**.5:.3f} n={W[(m,'a')][1]} 先{p((m,0)):.2f} 後{p((m,1)):.2f}",d['class_name'],d['agent'][:30],d.get('rating',d.get('kind','')),' '.join(f"{c[:2]}{p((m,c)):.2f}" for c in C))
