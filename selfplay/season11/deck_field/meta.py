"""1 つのモデル同士で、今のランキングのデッキを戦わせてデッキの強さを測る。lbget.py で lb.json を作ってから、cpu30m/code の中で

    python -B meta.py 種 秒 出力.json モデル.pt [候補の番号.json]
    python magg.py クラスごとの表示数 出力1.json 出力2.json
"""
import json,os,sys,random,time,collections
T=2; seed=int(sys.argv[1]); LIMIT=float(sys.argv[2]); OUT=sys.argv[3]; MODEL=sys.argv[4]
os.environ['OMP_NUM_THREADS']=str(T)
import numpy as np, torch
torch.set_num_threads(T)
import swb_core as sc
from fastnet import Policy, Space, prep
from train_ppo import Arena, masked
sc.load_bundle('bundle.json')
b=torch.load('space.pt',weights_only=False); sp=Space(b['args'],b['features'])
pol=Policy(sp, sp.pack(torch.load(MODEL,map_location='cpu',weights_only=False)['model']))
CI={c:i+1 for i,c in enumerate(['エルフ','ロイヤル','ウィッチ','ドラゴン','ナイトメア','ビショップ','ネメシス'])}
lb=json.load(open('lb.json')); u={}
for r in sorted(lb,key=lambda r:-r['rating']):
    if len(r['deckCardIds'])!=40: continue
    k=tuple(sorted(r['deckCardIds']))
    e=u.setdefault(k,dict(card_ids=list(k),class_id=CI[r['deckClass']],class_name=r['deckClass'],agent=r['name'],rating=r['rating'],n=0,games=0))
    if 1350<=r['rating']<=1750: e['n']+=1
    e['games']+=r['wins']+r['losses']
U=list(u.values()); OPP=[i for i,d in enumerate(U) if d['n']]; W=[U[i]['n'] for i in OPP]
CAND=json.load(open(sys.argv[5])) if len(sys.argv)>5 else [i for i,d in enumerate(U) if d['rating']>=1560]
print(len(U),'decks',len(CAND),'cand',len(OPP),'opp',flush=True)
rng=random.Random(seed)
class P(Arena):
    def _new_pair(s,i):
        if not hasattr(s,'k'): s.k=0; s.me=np.zeros(s.n,int); s.op=np.zeros(s.n,int); s.no=np.zeros(s.n,int)
        me=CAND[s.k%len(CAND)]; op=rng.choices(OPP,W)[0]
        s.me[i],s.op[i],s.no[i]=me,op,s.k; s.k+=1
        seat=int(rng.random()<.5); s.my_seat[i]=seat
        a,c=(list(U[me]['card_ids']),U[me]['class_id']),(list(U[op]['card_ids']),U[op]['class_id'])
        return (*a,*c) if seat==0 else (*c,*a)
class DD: old=set()
ar=P(1024,T,DD(),0.0,seed,rng); rows=[]; t=time.time()
with torch.inference_mode():
    while time.time()-t<LIMIT:
        o,m=ar.views(); x,tok,_=prep(sp,torch.from_numpy(o))
        act=masked(pol(x,tok)[0],torch.from_numpy(m).bool()).argmax(1)
        dp=ar.dp.astype(int).copy(); ar.step(act.numpy())
        di=np.flatnonzero(ar.done)
        for i in di:
            r=ar.rew[i]; rows.append((int(ar.no[i]),int(ar.me[i]),int(ar.op[i]),int(ar.second[i]),0.5 if r==0 else float((r>0)==(dp[i]==ar.my_seat[i]))))
        ar.redeal(di)
lim=int(ar.no.min()); rows=[r for r in rows if r[0]<lim]
json.dump({'decks':U,'rows':rows},open(OUT,'w'),ensure_ascii=False)
print(len(rows),time.time()-t)
