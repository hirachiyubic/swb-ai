import pickle,collections,math,sys
O=pickle.load(open('/home/user/w/same.pkl','rb')); n=len(O)
print('手番',n,'局',len({o['g'] for o in O}),'出した札が全部同じ %.2f'%(sum(o['same'] for o in O)/n))
g=lambda d,k:d.get(k,0)
allsame=lambda o:o['same'] and all(g(o['top'],k)==g(o['bot'],k) for k in('face','trade','evolve','super_evolve','xp','activate'))
print('要素まで全部同じ %.2f'%(sum(map(allsame,O))/n))
for lab,F in (('全体',lambda o:1),('先攻',lambda o:o['seat']==0),('後攻',lambda o:o['seat']==1),('T2-4',lambda o:o['t']<=4),('T5-7',lambda o:5<=o['t']<=7),('T8-',lambda o:o['t']>=8)):
    X=[o for o in O if F(o)]; m=len(X); print('--',lab,m,'札同じ %.2f'%(sum(o['same'] for o in X)/m),'全要素同じ %.2f'%(sum(map(allsame,X))/m))
    for k,nm in (('super_evolve','超進化'),('evolve','進化'),('xp','エクストラPP'),('face','顔攻撃'),('trade','盤面攻撃'),('play','出した枚数')):
        Y=[o for o in X if k!='xp' or o['canx']]
        if not Y: continue
        a=sum(g(o['top'],k)>0 and g(o['bot'],k)==0 for o in Y); b=sum(g(o['top'],k)==0 and g(o['bot'],k)>0 for o in Y); print('   %s 平均 上位%.2f BOT2 %.2f | 上位だけした%d BOT2だけした%d (対象%d) z%+.1f'%(nm,sum(g(o['top'],k) for o in Y)/len(Y),sum(g(o['bot'],k) for o in Y)/len(Y),a,b,len(Y),(b-a)/math.sqrt(max(1,a+b))))
c=collections.Counter()
for o in O: c.update({(k,'上位だけ'):v for k,v in (collections.Counter(o['ptop'])-collections.Counter(o['pbot'])).items()}); c.update({(k,'BOTだけ'):v for k,v in (collections.Counter(o['pbot'])-collections.Counter(o['ptop'])).items()})
print(c.most_common(16))
for f in (True,False): X=[o for o in O if allsame(o)==f]; print('全要素同じ' if f else '違う','上位のその後の勝率 %.2f (%d)'%(sum(o['win'] for o in X)/max(1,len(X)),len(X)))
