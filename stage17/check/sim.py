# 候補デッキ×重み。相手はランクマの分布（ネメシス型3を半分に増やす）を foe の重みが打つ
import os,sys,json,time,random,collections
TH=int(sys.argv[1]); os.environ['OMP_NUM_THREADS']=str(TH)
sys.path.insert(0,'/home/user/v4'); os.chdir('/home/user/v4')
import numpy as np,torch,contextlib; torch.set_num_threads(TH)
import train_token as tt, swb_core as sc
from train_ppo import Arena
sc.load_bundle('bundle.json'); dev=torch.device('cpu'); amp=contextlib.nullcontext
P=dict(bc='/home/user/w/bc_a.pt',v2='start.pt',v3='/mnt/project-files/token16_v3/token_v3_policy_6.67Mgames.pt',v4='/mnt/project-files/token16_v4/token_v4_nm_final_9.77Mgames_240min.pt')
L=lambda k:tt.Tok(tt.load(torch.load(P[k],map_location='cpu',weights_only=False)).eval(),dev,amp,128)
opp=json.load(open('/home/user/w/opp.json')); cand=json.load(open('/home/user/w/cand.json'))
foe=L(sys.argv[2]); N=int(sys.argv[3]); out=sys.argv[4]
def run(me,key,seed=int(os.environ.get('SEED','77'))):
    c=cand[key]; rng=random.Random(seed); d=tt.make_decks(rng,['ranked'],focus=dict(card_ids=c['card_ids'],class_id=c['class_id'],opponents=opp))
    k=len(opp); s3=sum(o['seen'] for o in opp if o['type']==3); so=sum(o['seen'] for o in opp)-s3
    d.pool=d.pool[-k:]; d.weights=[.5*o['seen']/(s3 if o['type']==3 else so) for o in opp]
    n=min(256,N); ar=Arena(n,TH,d,0.0,seed,rng); order=np.arange(n); st=n; r=np.full(N,np.nan); l=np.zeros(N,int); q=np.zeros(N,int)
    while np.isnan(r).any():
        o,m=ar.views(); o,m=torch.from_numpy(o),torch.from_numpy(m).bool(); act=np.zeros(n,np.int64); dp=ar.dp.astype(np.int64)
        for p,w in((me,dp==ar.my_seat),(foe,dp!=ar.my_seat)):
            i=np.flatnonzero(w)
            if len(i): t=torch.from_numpy(i); act[i]=p(o[t],tt.merge(o[t],m[t]))[0].argmax(1).numpy()
        ar.step(act); di=np.flatnonzero(ar.done)
        for i in di:
            if order[i]<N: r[order[i]]=.5 if ar.rew[i]==0 else float((ar.rew[i]>0)==(dp[i]==ar.my_seat[i])); l[order[i]]=ar.second[i]; q[order[i]]=ar.opp_class[i]
            order[i]=st; st+=1
        ar.redeal(di)
    return r,l,q
for job in sys.argv[5:]:
    k,key=job.split(':'); t=time.time(); r,l,q=run(L(k),key)
    a=lambda m:f'{r[m].mean():.3f}±{r[m].std()/max(1,m.sum())**.5:.3f}'
    s=f"{job} {cand[key]['name'][:16]} 対ネメ {a(q==7)} (先{r[(q==7)&(l==0)].mean():.2f} 後{r[(q==7)&(l==1)].mean():.2f}) 他 {a(q!=7)} "+' '.join(f'{c[:2]}{r[q==i+1].mean():.2f}' for i,c in enumerate(tt.CLASSES))+f' {time.time()-t:.0f}s'
    print(s,flush=True); open(out,'a').write(s+'\n')
