# 先読みなしで、ナイトメア（ランクマの登録デッキ）対 ランクマで当たったネメシスのデッキ。自分だけ重みを替え、相手はいつもv2。同じデッキ・席・種で比べる
import json,sys,time,glob,collections,numpy as np
sys.path.insert(0,'/home/user/w/tok'); sys.path.insert(0,'/home/user/w/nr/native/fasttoken'); from fasttoken import Fast
import swb_core as sc; sc.load_bundle('/home/user/w/tok/bundle.json')
lim,seed,out,foe=float(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4]
F={'v3':'/tmp/v3p.tkn','v4mid':'fast/token_v4mid_policy.tkn','v4':'fast/token_v4_policy.tkn'}; P={k:Fast(v) for k,v in F.items()}; P['foe']=Fast(foe)
my=None; decks=[]
for r in('rv_64x256','rv_v2_32x128','rv_v3_32x128','rv_v4mid','rv'):
    for p in glob.glob(f'{r}/nm*/states/*.jsonl'):
        s=json.loads(open(p).readline()); b=s['battle']; a,z=('first','second') if s['yourSeat']==0 else ('second','first')
        d=[x['cardId'] for x in b[z]['initialDeck']]; c=collections.Counter((x//10000)%10 for x in d); c.pop(0,None); k=c.most_common(1)[0][0]
        my=[x['cardId'] for x in b[a]['initialDeck']]; decks.append((r,k,d))
nem=[x for x in decks if x[1]==7]; oth=[x for x in decks if x[1]!=7]; print(len(my),len(nem),len(oth),flush=True)
rng=np.random.default_rng(seed); t0=time.time()
while time.time()-t0<lim:
    J=[]
    for q in range(48):
        r,k,d=(nem if q%3 else oth)[rng.integers(len(nem if q%3 else oth))]; fi=int(rng.integers(2)); sd=int(rng.integers(1<<40))
        try: J+=[(n,r,k,fi,sd,sc.new_game(sorted(my),5,sorted(d),k,sd,fi)) for n in F]
        except Exception as e: print('作れない',repr(e)[:100]); 
    act=[j for j in J]
    while True:
        act=[j for j in act if not(j[5].terminated or j[5].truncated)]
        if not act: break
        G=collections.defaultdict(list)
        for j in act: G[j[0] if (j[5].decision_player() if callable(j[5].decision_player) else j[5].decision_player)==0 else 'foe'].append(j[5])
        for n,L in G.items():
            o=np.stack([np.frombuffer(g.observation_v4(),np.uint8) for g in L]); m=np.zeros((len(L),112),np.uint8)
            for i,g in enumerate(L): m[i,g.legal_actions()]=1
            a=P[n].policy(o,m)[1].argmax(1)
            for i,g in enumerate(L): g.step(int(a[i]))
    with open(out,'a') as h:
        for n,r,k,fi,sd,g in J: h.write(json.dumps([n,r,k,fi,sd,None if g.winner is None else int(g.winner==0)])+'\n')
