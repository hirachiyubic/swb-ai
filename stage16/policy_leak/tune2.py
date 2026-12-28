"""先打ちの採点で方策を教え直す。python tune.py 出力.pt 元.pt データ... [--w 4 --tau .05 --lr 3e-5 --ep 4]
教師 = softmax(max(元の log π, -4) + 形勢/τ)。元の一番手が、最善より 0.04（2 点）以上悪い局面は w 倍に重くする。形勢判断は元のまま保つ。"""
import sys,glob,argparse,time; sys.path.insert(0,'/home/user/x/v3z')
import numpy as np,torch,torch.nn.functional as F,tokennet as TN,warnings; warnings.filterwarnings('ignore')
ap=argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('src'); ap.add_argument('data',nargs='+'); ap.add_argument('--w',type=float,default=4); ap.add_argument('--tau',type=float,default=.05); ap.add_argument('--lr',type=float,default=3e-5); ap.add_argument('--ep',type=int,default=4); ap.add_argument('--bs',type=int,default=256); ap.add_argument('--threads',type=int,default=4); x=ap.parse_args()
torch.set_num_threads(x.threads); torch.manual_seed(0); Z=[np.load(f) for d in x.data for f in sorted(glob.glob(d+'/*.npz'))]; cat=lambda k:np.concatenate([z[k] for z in Z])
obs,mask,q,g=torch.from_numpy(cat('obs')),torch.from_numpy(cat('mask')).bool(),torch.from_numpy(cat('q')),cat('g'); ok=~q.isnan(); q=torch.where(ok,q,torch.tensor(-9.)); N=len(obs)
ck=torch.load(x.src,map_location='cpu',weights_only=False); net=TN.load(ck); old=TN.load(ck).eval(); amp=lambda:torch.autocast('cpu',dtype=torch.bfloat16)
def run(n,m):
    n.eval(); L=[];V=[]
    with torch.no_grad(),amp():
        for i in range(0,N,512): L.append(n(obs[i:i+512],ok[i:i+512],128)[0]) ; V.append(n(obs[i:i+512],m[i:i+512],128)[1])
    return torch.cat(L).float(),torch.cat(V).float()
no=torch.zeros_like(mask); lo,vo=run(old,no); lp0=torch.log_softmax(lo,1); top=q.max(1)[0]; reg=lambda l:(top-q.gather(1,l.masked_fill(~ok,-1e9).argmax(1,keepdim=True))[:,0])
r0=reg(lo); miss=r0>.04; te=torch.from_numpy(np.asarray([hash((int(a),7))%10==0 for a in g])); tr=(~te).nonzero()[:,0]
tgt=torch.softmax((lp0.clamp(min=-4)+(q-top[:,None])/x.tau).masked_fill(~ok,-1e9),1); w=torch.where(miss,x.w,1.)
print(f'局面 {N} 選び間違い(2点以上) {miss.float().mean():.1%} 見かけの損 {50*r0.mean():.2f}点 / 確認用 {50*r0[te].mean():.2f}点 ({int(te.sum())})',flush=True)
opt=torch.optim.AdamW([p for p in net.parameters()],lr=x.lr,weight_decay=1e-4); S=x.ep*(len(tr)//x.bs); s=0; ema={k:v.clone() for k,v in net.state_dict().items()}; t0=time.time()
for ep in range(x.ep):
    net.train()
    for idx in tr[torch.randperm(len(tr))].split(x.bs):
        if len(idx)<x.bs or s>=S: continue
        s+=1; k=len(idx)//4
        with amp(): l,v=net(torch.cat([obs[idx],obs[idx[:k]]]),torch.cat([ok[idx],no[idx[:k]]]),128)
        lp=torch.log_softmax(l[:len(idx)].float(),1).clamp(min=-30); t=tgt[idx]; lT=torch.log_softmax((l[:len(idx)].float()/3).masked_fill(~ok[idx],-1e9),1); pT=torch.softmax((lo[idx]/3).masked_fill(~ok[idx],-1e9),1); kl=(lT.exp()*(top[idx][:,None]-q[idx]).masked_fill(~ok[idx],0)).sum(1)*10+.5*(pT*(pT.clamp(min=1e-9).log()-lT.clamp(min=-60))).masked_fill(~ok[idx],0).sum(1)
        loss=(kl*w[idx]).sum()/w[idx].sum()+(v[len(idx):].float()-vo[idx[:k]]).square().mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        for p in opt.param_groups: p['lr']=x.lr*min(1,s/30)*(1-.9*s/S)
        opt.step()
        for kk,vv in net.state_dict().items(): ema[kk].lerp_(vv,.02) if vv.is_floating_point() else ema[kk].copy_(vv)
    ln,vn=run(net,no); r=reg(ln); print(f'周{ep+1} 見かけの損 学習 {50*r[~te].mean():.2f} 確認用 {50*r[te].mean():.2f}点 ±{50*(r[te]-r0[te]).std()/te.sum()**.5:.2f} 形勢のずれ {(vn[te]-vo[te]).square().mean()**.5:.4f} {time.time()-t0:.0f}秒',flush=True)
net.load_state_dict(ema); torch.save(TN.ckpt(net),x.out)
