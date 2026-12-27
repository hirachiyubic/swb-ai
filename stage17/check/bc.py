# 上位のキマイラウィッチの手を、v3 に写す。検証は局ごとに分ける
import sys,glob,time,random,math; sys.path.insert(0,'/home/user/v4')
import numpy as np,torch; torch.set_num_threads(4); torch.manual_seed(0)
from tokennet import load,ckpt,merge
EP,LR,OUT=int(sys.argv[1]),float(sys.argv[2]),sys.argv[3]
fs=sorted(glob.glob('d/*.npz'));random.Random(0).shuffle(fs);nv=33
def ld(f):
    z=[np.load(x) for x in f];g=lambda k:torch.from_numpy(np.concatenate([a[k] for a in z]));o,m=g('obs'),g('mask').bool();mm=merge(o,m);h=g('hit').bool()&mm;ok=h.any(1)&(mm.sum(1)>1)
    return o[ok],mm[ok],h[ok],g('win').float()[ok]
V,Tr=ld(fs[:nv]),ld(fs[nv:]);print(len(V[0]),len(Tr[0]),flush=True)
ck=torch.load('/mnt/project-files/token16_v3/token_v3_policy_6.67Mgames.pt',map_location='cpu',weights_only=False);net=load(ck)
def loss(o,m,h,w):
    lg,v=net(o,m,128);lp=torch.log_softmax(lg,1);return -torch.logsumexp(lp.masked_fill(~h,-1e9),1).mean(),(h.gather(1,lg.argmax(1)[:,None])).float().mean(),(v-w).square().mean()
def ev():
    net.eval()
    with torch.no_grad(): r=np.array([[float(x) for x in loss(*[t[i:i+512] for t in V])] for i in range(0,len(V[0]),512)])
    net.train(); return r.mean(0).round(4)
t=time.time();print('元',ev(),flush=True)
opt=torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=1e-2);n=len(Tr[0]);B=128;S=EP*math.ceil(n/B);k=0;best=9
for e in range(EP):
    for idx in torch.randperm(n).split(B):
        for q in opt.param_groups:q['lr']=LR*min(1,(k+1)/30)*(.05+.95*.5*(1+math.cos(math.pi*k/S)))
        a,b,c=loss(*[x[idx] for x in Tr]);opt.zero_grad();(a+.1*c).backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();k+=1
    r=ev();print(e+1,'検証 損失・一致・価値',r,f'{time.time()-t:.0f}s',flush=True)
    if r[0]<best: best=r[0];torch.save(ckpt(net,count=ck.get('count',{})),OUT)
