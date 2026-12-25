import json,os,sys,random,time
T=2; seed=int(sys.argv[1]); LIMIT=float(sys.argv[2])
os.environ['OMP_NUM_THREADS']=str(T)
import numpy as np, torch
torch.set_num_threads(T)
import swb_core as sc
from fastnet import Policy, Space, prep
from train_ppo import Arena, masked
sc.load_bundle('bundle.json')
b=torch.load('space.pt',weights_only=False); sp=Space(b['args'],b['features'])
pol=Policy(sp, sp.pack(torch.load('step_50.16M.pt',map_location='cpu',weights_only=False)['model']))
D=json.load(open('decks14.json'))['decks']; u={}
for d in D:
    if d['kind']!='variant': u.setdefault(tuple(sorted(d['card_ids'])),d)
U=list(u.values()); rk=[i for i,d in enumerate(U) if d['kind']=='ranked']
nc={}
for i in rk: nc[U[i]['class_id']]=nc.get(U[i]['class_id'],0)+1
rng=random.Random(seed)
class P(Arena):
    def _new_pair(s,i):
        if not hasattr(s,'k'): s.k=0; s.me=np.zeros(s.n,int); s.op=np.zeros(s.n,int); s.no=np.zeros(s.n,int)
        me=s.k%len(U); op=rng.choices(rk,[1/nc[U[j]['class_id']] for j in rk])[0]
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
# 短い局への偏りを避けるため、未終了の最小番号より前だけを使う
lim=int(ar.no.min()); rows=[r for r in rows if r[0]<lim]
json.dump({'decks':[{k:d[k] for k in('class_name','agent','kind','card_ids')} for d in U],'rows':rows},open(f'field_{seed}.json','w'))
print(len(rows),time.time()-t)
