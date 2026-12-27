import json,sys,collections,glob
L={}
for f in sys.argv[1:]:
    for l in open(f): n,r,k,fi,sd,w=json.loads(l); L.setdefault((r,k,fi,sd),{})[n]=w
def show(t,sel):
    S=[v for k,v in L.items() if sel(k) and len(v)==3 and None not in v.values()]; N=len(S)
    if N: print(t,N,*[f"{n} {sum(v[n] for v in S)/N:.1%}" for n in('v3','v4mid','v4')],f"差v4-途中 {sum(v['v4']-v['v4mid'] for v in S)/N:+.1%} ±{(sum((v['v4']-v['v4mid'])**2 for v in S)**.5/N):.1%}")
show('ネメシス全部',lambda k:k[1]==7); show('  先攻(fi=0)',lambda k:k[1]==7 and k[2]==0); show('  後攻(fi=1)',lambda k:k[1]==7 and k[2]==1); show('  今回当たったデッキ',lambda k:k[1]==7 and k[0]=='rv'); show('ほか',lambda k:k[1]!=7)
