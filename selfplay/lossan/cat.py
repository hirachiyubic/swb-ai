# 後攻のタイトロープキャットとエクストラPPを、BOT2 と上位で比べる（/home/user/w/feat.pkl を読む）
import pickle,math,collections
F=pickle.load(open('/home/user/w/feat.pkl','rb')); US='swbai-nm-lethal'; E=lambda r:1/(1+10**((r['Ro']-r['R'])/400)); CAT=10752110
def ci(X): 
    v=[r['win']-E(r) for r in X]; n=len(v); return '%d局 期待との差%+.3f±%.3f'%(n,sum(v)/n,.48/n**.5) if n else '0'
for nm,G in(('BOT2',[r for r in F if r['name']==US]),('上位',[r for r in F if r['name']!=US and r['R']>=1850])):
    X=[r for r in G if r['seat']==1]
    a=[r for r in X if any(t==4 and n=='タイトロープキャット' for t,n in r['plays'])]; ids={r['id'] for r in a}
    print(nm,'T4に猫',len(a)/len(X),ci(a),'| T5に猫',ci([r for r in X if r['id'] not in ids and any(t==5 and n=='タイトロープキャット' for t,n in r['plays'])]),'| ほか',ci([r for r in X if not any(t in(4,5) and n=='タイトロープキャット' for t,n in r['plays'])]))
    k=[r for r in X if r['mull'] and CAT in r['mull'][0]]; print('  配られた',len(k),'残した',sum(CAT in r['mull'][1] for r in k)/max(1,len(k)))
    c=collections.Counter(); 
    for s in(0,1):
        d=collections.Counter();q=collections.Counter()
        for r in G:
            if r['seat']==s and r['mull']: d.update(r['mull'][0]); q.update(r['mull'][1])
        print('  残す率','先後'[s],{i:round(q[i]/d[i],2) for i in sorted(d) if d[i]>15},'残した枚数 %.2f'%(sum(q.values())/max(1,sum(r['seat']==s for r in G))))
    for t in(1,2,3,4,5): print('  EXPP',t,ci([r for r in X if r['xpp'] and r['xpp'][0][0]==t]),collections.Counter(r['xpp'][0][1] for r in X if r['xpp'] and r['xpp'][0][0]==t).most_common(4))
