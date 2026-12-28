"""手元の対戦：自分は nm6 のナイトメア40枚（先読みなし）、相手はランクマ340試合で当たったデッキだけ。席と相手クラス別に、勝率と形勢の見込みを出す。
   python sim.py 名前 試合数 相手(v4|own|nm6) [自分の重み]。own はクラスごとの専用の重み"""
import sys,json,collections,random,time,os
sys.path.insert(0,'/mnt/project-files/cpu_token_classes/code'); sys.argv,av=[sys.argv[0]],sys.argv[1:]
from common import *; import train_token as TT, numpy as np
name,N,riv=av[0],int(av[1]),av[2]; me=av[3] if len(av)>3 else '/mnt/project-files/cpu_token/nm6/steps/step_0151.1M.pt'
torch.set_num_threads(4); load_bundle(); C=HERE; FN='/mnt/project-files/cpu_token_classes/final/'
G=[json.loads(l) for l in open('/home/user/w/an/games.jsonl')]
foc=json.loads((HERE/'focus_nightmare6.json').read_text()); cnt=collections.Counter((a['cls'],tuple(a['deck'])) for a in G)
foc['opponents']=[{'class_id':c,'card_ids':list(d),'seen':k} for (c,d),k in cnt.items()]
A=Actor(net_of(me),4); own={1:'elf_tempo',2:'royal_enhance',3:'witch_spell',4:'dragon_face',5:'nightmare_aggro',6:'bishop_rabbit',7:'nemesis_doll'}
B={c:Actor(net_of(FN+own[c]+'.pt'),4) for c in own} if riv=='own' else {0:Actor(net_of(os.environ['RP']),4)} if riv=='x' else {0:Actor(net_of({'v4':str(HERE/'v4.pt'),'nm6':'/mnt/project-files/cpu_token/nm6/steps/step_0151.1M.pt'}[riv]),4)}
O=os.environ.get('ONLY'); foc['opponents']=[o for o in foc['opponents'] if not O or (o['class_id']==3 and (11034120 in o['card_ids'])==(O=='chimera'))]; rng=random.Random(5); seed=5; n=min(1024,N); d=make_decks(rng,['ranked'],focus=foc); k=len(foc['opponents']); d.weights=[0.]*(len(d.weights)-k)+list(d.weights[-k:])
ar=TT.Arena(n,4,d,0.0,seed,rng); order=np.arange(n); started=n; R=[None]*N; V=[collections.OrderedDict() for _ in range(n)]; t0=time.time()
while any(r is None for r in R):
    o,m=ar.views(); o,m=torch.from_numpy(o),torch.from_numpy(m).bool(); act=np.zeros(n,np.int64); dp=ar.dp.astype(np.int64); mine=dp==ar.my_seat; oc=np.array(ar.opp_class)
    i=np.flatnonzero(mine)
    if len(i):
        t=torch.from_numpy(i); lg,v=A(o[t],TT.merge(o[t],m[t])); act[i]=lg.argmax(1).numpy()
        for a,b in zip(i,v.numpy()):
            g=ar.env.game(int(a)); V[a].setdefault(getattr(g,'turn',0) if not callable(getattr(g,'turn',0)) else g.turn(),float(b))
    for c,P in B.items():
        i=np.flatnonzero(~mine&((oc==c)|(c==0)))
        if len(i): t=torch.from_numpy(i); act[i]=P(o[t],TT.merge(o[t],m[t]))[0].argmax(1).numpy()
    ar.step(act); di=np.flatnonzero(ar.done)
    for i in di:
        if order[i]<N:
            w=.5 if ar.rew[i]==0 else float((ar.rew[i]>0)==(dp[i]==ar.my_seat[i])); R[order[i]]=(int(ar.second[i]),int(oc[i]),w,list(V[i].items()))
        V[i]=collections.OrderedDict(); order[i],started=started,started+1
    ar.redeal(di)
json.dump(R,open(f'/home/user/w/an/sim_{name}.json','w'))
f=lambda g:f'{np.mean([x[2] for x in g]):.1%} ({len(g)})' if g else '-'
print(name,riv,'全体',f(R),'先攻',f([r for r in R if not r[0]]),'後攻',f([r for r in R if r[0]]),round(time.time()-t0),'秒')
CN={1:"エルフ",2:"ロイヤル",3:"ウィッチ",4:"ドラゴン",5:"ナイトメア",6:"ビショップ",7:"ネメシス"}
for s in(0,1): print(' 後攻' if s else ' 先攻',{CN[c]:f([r for r in R if r[0]==s and r[1]==c]) for c in CN})
