import json,sys,math
R=json.load(open(sys.argv[1]))
for c,X in R.items():
    I=list(X); print(c,len(I),'%.2f秒/手'%(sum(X[i]['t'] for i in I)/len(I)))
    def sc(f,pf=-5.):
        h=n=ch=0
        for i in I:
            x=X[i]; a=str(f(x)) if x['q'] else str(x['a']); k=x['ks'][a]; h+=k[0]; n+=k[1]; ch+=a!=str(x['a'])
        return '%.1f/%.1f(変更%d)'%(100*h/len(I),100*n/len(I),ch)
    print('  探索',sc(lambda x:x['a']),end=' ')
    for j in range(len(X[I[0]]['pr'])):
        print('\n  方策',j,'単独',sc(lambda x:max(x['pr'][j],key=x['pr'][j].get)),end=' ')
        for w in(.005,.01,.02,.04,.08,.15): print(w,sc(lambda x:max(x['q'],key=lambda a:x['q'][a]+w*max(-6,x['pr'][j].get(a,-9)))),end=' ')
    print('\n  平均',end=' ')
    for w in(.005,.01,.02,.04,.08,.15): print(w,sc(lambda x:max(x['q'],key=lambda a:x['q'][a]+w*max(-6,sum(p.get(a,-9) for p in x['pr'][:3])/3))),end=' ')
    print()
