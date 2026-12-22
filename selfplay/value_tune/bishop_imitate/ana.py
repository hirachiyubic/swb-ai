import json,collections,math
from collections import Counter,defaultdict
lb={r['agentId']:r for r in json.load(open('lb.json'))}; G=json.load(open('meta.json'))
CL=['エルフ','ロイヤル','ウィッチ','ドラゴン','ナイトメア','ビショップ','ネメシス']
KIN={10061210:2,10062210:2,10861110:3,10861120:2,10863110:3,10864120:3,10962120:3,11002110:3,11061110:3,11062110:3,11062120:1,11062310:3,11063110:3,11063310:3,11064110:3}
def grp(a):
    k=Counter(lb[a]['deckCardIds']); o=sum((k&Counter(KIN)).values())
    if o<28: return 'その他'
    return 'エクシアス2-3枚' if k[11001110]>=2 else 'なし(今の型)'
S=defaultdict(lambda:[0,0,0.])
P=defaultdict(lambda:[0,0,0.])
for g in G:
    b=g['_b'];s=0 if g['firstAgentId']==b else 1
    o=g['secondAgentId'] if s==0 else g['firstAgentId']
    if o not in lb or not g.get('isRated'): continue
    r=g['firstAgentRating'] if s==0 else g['secondAgentRating']; q=g['secondAgentRating'] if s==0 else g['firstAgentRating']
    if not r or not q or r<1500: continue
    e=1/(1+10**((q-r)/400)); w=g['winnerSeat']==s
    for k in ((grp(b),lb[o]['deckClass']),(grp(b),'計'),(grp(b),'先攻' if s==0 else '後攻')):
        S[k][0]+=w;S[k][1]+=1;S[k][2]+=e
    if lb[o]['deckClass']=='エルフ': P[b][0]+=w;P[b][1]+=1;P[b][2]+=e
for gr in ['エクシアス2-3枚','なし(今の型)','その他']:
    print(gr,len({g['_b'] for g in G if grp(g['_b'])==gr}),'体')
    for c in CL+['計','先攻','後攻']:
        w,n,e=S[gr,c]
        if n: print(f'  {c} {w}/{n} {100*w/n:.1f}% 期待{100*e/n:.1f}% 差{100*(w-e)/n:+.1f}±{50/n**.5:.1f}')
print('エルフ戦 個別')
for a,(w,n,e) in sorted(P.items(),key=lambda x:-(x[1][0]-x[1][2])/x[1][1]):
    if n>=25: print(f"{lb[a]['name']} {lb[a]['rating']} {grp(a)} {w}/{n} 差{100*(w-e)/n:+.1f}")
