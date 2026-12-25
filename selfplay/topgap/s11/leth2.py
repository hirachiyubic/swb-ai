import re
s=open('/home/user/swb-ai/selfplay/topgap/leth.py').read()
a,b=s.split("if __name__=='__main__':")
a=a.replace('lethal_nodes=200000,lethal_worlds=4,lethal_ms=4000','lethal_nodes=200000,lethal_worlds=4,lethal_ms=4000')
a=a.replace("D=RD.convert","D=RD.convert")
exec(compile(a,'leth_base','exec'))
if __name__=='__main__':
    n=int(sys.argv[1]); R=pickle.load(open('mull2.pkl','rb')); random.seed(1); t0=time.time()
    A=sorted([r for r in R if r['name']=='swbai-nm-11'],key=lambda r:r['t'] or '')[-n:]; B=[r for r in R if r['name']!='swbai-nm-11']; random.shuffle(B)
    for nm,X in (('us',A),('top',B[:n])):
        with mp.Pool(2) as P: Y=[y for z in P.imap_unordered(job,[(f"/home/user/w/g/{r['g']}.gz",r['seat']) for r in X]) for y in z]
        ok=[y for y in Y if y[5] is not None]; h=[y for y in ok if y[5]]
        print(nm,'局',len(X),'手番',len(Y),'再現不可',len(Y)-len(ok),'確実リーサル',len(h),'その手番で勝ち',sum(y[4] for y in h),'見逃し',len(h)-sum(y[4] for y in h),'リーサルなし判定で勝ち',sum(y[4] for y in ok if not y[5]),'%.0f秒'%(time.time()-t0),flush=True); pickle.dump(Y,open(f'leth_{nm}.pkl','wb'))
