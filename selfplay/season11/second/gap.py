import pickle,sys,collections,numpy as np
CN={int(k):v for k,v in __import__('json').load(open('/home/user/sec/w/names.json')).items()}
for n in sys.argv[1:]:
    A=pickle.load(open(n+'.pkl','rb')); print('==',n,len(A),'手番')
    pl=lambda K: collections.Counter(k[1] for k in K if k[0]=='play')
    for lo,hi in ((1,3),(4,5),(6,7),(8,20),(1,20)):
        B=[r for r in A if lo<=r['t']<=hi]; f=lambda g,s: np.mean([g(r['k'+s],r) for r in B])
        if not B: continue
        c=lambda ty: (lambda K,r: sum(k[0]==ty for k in K)); at=lambda L: (lambda K,r: sum(k[0]=='attack' and (k[2]=='leader')==L for k in K))
        print(f'T{lo}-{hi} n={len(B)} 同じ札{np.mean([pl(r["ko"])==pl(r["kb"]) for r in B]):.2f}',' '.join(f'{nm} {f(g,"o"):.2f}/{f(g,"b"):.2f}' for nm,g in (('札',c('play')),('進化',c('evolve')),('超進化',c('super_evolve')),('顔攻撃',at(True)),('盤面攻撃',at(False)),('融合',c('begin_fusion')))),'XP可%d %.2f/%.2f'%(sum(r['canx'] for r in B),np.mean([r['xh'] for r in B if r['canx']]) if any(r['canx'] for r in B) else 0,np.mean([r['xb'] for r in B if r['canx']]) if any(r['canx'] for r in B) else 0))
        h,b=np.mean([r['ah'] for r in B],0),np.mean([r['ab'] for r in B],0); print('   終わりの形 自分体力,数,攻,体 相手体力,数,攻,体  上位',h.round(2),'Bot',b.round(2))
    E=collections.Counter(); H=collections.Counter()
    for r in A: H.update(pl(r['ko'])); E.update(pl(r['kb']))
    D=sorted(set(H)|set(E),key=lambda c:-(H[c]-E[c])/ (H[c]+E[c]+20)**.5); print('上位が多い',[(CN.get(c,c),H[c],E[c]) for c in D[:9]]); print('Botが多い',[(CN.get(c,c),H[c],E[c]) for c in D[::-1][:9]])
