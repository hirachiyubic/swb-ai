# マリガンの残し方の比較：nm6 の重み・先読みなし・相手は v4。同じ種で 4 通り。mu3.py 秒 種 出力
import sys,json,time,numpy as np
sys.path.insert(0,'/home/user/w/tok'); sys.path.insert(0,'/home/user/w/nr/native/fasttoken'); from fasttoken import Fast
import swb_core as sc; sc.load_bundle('/home/user/w/tok/bundle.json')
F=json.load(open('/tmp/t17/focus_nightmare6.json')); me=sorted(F['card_ids']); K=json.load(open('/home/user/w/src/data/cards.json'))['cards']
key={tuple(K[str(c)][i] for i in(0,2,3)):c for c in set(me)}; assert len(key)==14,len(key)
def hand(g):
    o=g.observation(); r=[]
    for i in range(4): b=o[H+8*i:H+8*i+8]; r.append(key[(b[2],b[3],b[4])])
    return r
g=sc.new_game(me,5,me,5,1,0); o=g.observation(); H=o.index(b'\x06\x05\x04')-2
if len(sys.argv)<2:
    print(H,hand(g)); 
    for a in(45,46,47,49,53,60):
        h=sc.new_game(me,5,me,5,1,0); h.step(a); h.step(45); print(a,hand(h))
    sys.exit()
MID={10952110:2,11054120:2,11154120:2,10851120:1,10753310:1,10752110:1}
CLS={1:{10752110:1,10753310:1,11002110:1},2:{10752110:1,10754110:1,10952110:2,11002110:1,11054120:2},3:{10752110:1,10753310:2,10754110:1,10952110:2,11002110:1,11054120:2},4:{10752110:1,10753310:1,10754110:1,10952110:2,11002110:1,11054120:2},5:{10752110:1,10754110:1,10952110:2,11002110:1,11054120:1},6:{10752110:1,10753310:1,10952110:1,11002110:1,11054120:2},7:{10752110:1,10753310:1,10754110:1,10952110:1,11002110:1,11054120:2}}
def act(kind,h,k):
    if kind=='cost': keep=[K[str(c)][0]<=3 for c in h]
    else:
        T=dict(MID if kind=='mid' else CLS[k]); keep=[]
        for c in h: keep.append(T.get(c,0)>0); T[c]=T.get(c,0)-1
    return 45+sum(1<<i for i,x in enumerate(keep) if x!=KEEPBIT0)
KEEPBIT0=json.load(open('/tmp/bit'))
lim,seed,out=float(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; P={'me':Fast('/home/user/w/fast/token_nm6_policy.tkn'),'op':Fast('/home/user/w/fast/token_v4_policy.tkn')}
O=F['opponents']; w=np.array([x['seen'] for x in O]); w/=w.sum(); rng=np.random.default_rng(seed); t0=time.time()
while time.time()-t0<lim:
    J=[]
    for q in range(48):
        x=O[rng.choice(len(O),p=w)]; fi=int(rng.integers(2)); sd=int(rng.integers(1<<40))
        for kd in('own','cost','mid','seat'): J.append([kd,x['class_id'],fi,sc.new_game(me,5,sorted(x['card_ids']),x['class_id'],sd,fi),None])
    act_=J
    while True:
        act_=[j for j in act_ if not(j[3].terminated or j[3].truncated)]
        if not act_: break
        G={'me':[],'op':[]}
        for j in act_:
            x=j[3].decision_player; x=x() if callable(x) else x; G['me' if x==0 else 'op'].append(j)
        for n,L in G.items():
            if not L: continue
            o=np.stack([np.frombuffer(j[3].observation_v4(),np.uint8) for j in L]); m=np.zeros((len(L),112),np.uint8)
            for i,j in enumerate(L): m[i,j[3].legal_actions()]=1
            A=np.where(m,P[n].policy(o,m)[1],-1e9).argmax(1)
            for i,j in enumerate(L):
                a=int(A[i])
                if n=='me' and m[i,60] and m[i,45]:
                    h=hand(j[3]); 
                    if j[0]!='own': a=act(j[0],h,j[1])
                    j[4]=[h,[not ((a-45)>>b&1) for b in range(4)]]
                j[3].step(a)
    with open(out,'a') as f:
        for j in J: f.write(json.dumps([j[0],j[1],j[2],None if j[3].winner is None else int(j[3].winner==0),j[4]])+'\n')
