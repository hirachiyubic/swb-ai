"""席(先攻/後攻)とクラス別に A対B を測る。greedy"""
import os,sys,json,random,time
os.environ.setdefault("GOMP_SPINCOUNT","1000")
sys.path.insert(0,os.path.expanduser('~/work/code'))
import numpy as np, torch
from fduel import *
def run(a,b,rows,games,seed=1,envs=1536,threads=4):
    import tempfile
    fh=tempfile.NamedTemporaryFile("w",suffix=".json",delete=False); json.dump({"decks":rows},fh); fh.close()
    rng=random.Random(seed); decks=Decks(Path(fh.name),"","uniform",1.0,rng,Path(fh.name)); decks.weights=decks.my_weights
    envs=min(envs,games); ar=Arena(envs,threads,decks,0.0,seed,rng)
    # 自分のクラスを知るため _new_pair を包む
    cls=np.zeros((envs,2),int); orig=ar._new_pair
    key={tuple(d["card_ids"]):d["class_id"] for d in rows}
    def np2(i):
        p=orig(i); cls[i]=(p[1],p[3]); return p
    ar._new_pair=np2
    ar.redeal(np.arange(envs))
    pa,pb=Policy(sp,a),Policy(sp,b); order,started=np.arange(envs),envs
    out=np.full((games,5),np.nan); steps=np.zeros(envs)
    with torch.inference_mode():
        while np.isnan(out[:,0]).any():
            o,m=ar.views(); x,tok,_=prep(sp,torch.from_numpy(o)); m=torch.from_numpy(m).bool()
            acting=ar.dp.astype(np.int64); mine=torch.from_numpy(acting==ar.my_seat); act=torch.zeros(envs,dtype=torch.long)
            for p,who in ((pa,mine),(pb,~mine)):
                i=who.nonzero().squeeze(1)
                if len(i): act[i]=masked(p(x[i],tok[i])[0],m[i]).argmax(1)
            ar.step(act.numpy()); steps+=1
            di=np.flatnonzero(ar.done)
            for i in di:
                if order[i]<games:
                    r=ar.rew[i]; s=ar.my_seat[i]
                    out[order[i]]=(0.5 if r==0 else float((r>0)==(acting[i]==s)), ar.second[i], cls[i,s], cls[i,1-s], steps[i])
                order[i],started=started,started+1; steps[i]=0
            ar.redeal(di)
    return out
def show(o,t):
    f=lambda s:f"{o[s,0].mean():.3f}±{o[s,0].std()/max(1,s.sum())**.5:.3f}"
    sec=o[:,1]==1
    print(t,"全体",f(sec|~sec),"先攻",f(~sec),"後攻",f(sec),"手数",o[:,4].mean().round(1),flush=True)
    print("  クラス別(先/後):",{int(c):(f((o[:,2]==c)&~sec),f((o[:,2]==c)&sec)) for c in range(1,8)},flush=True)
