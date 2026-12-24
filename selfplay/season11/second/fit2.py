# 打ってみた結果（roll.py）に合わせて、後攻のときの最後の層の補正を決める： fit2.py n_eda|r_c1 クラス 出力名 [作る正則化]
import glob,pickle,sys,numpy as np,torch; sys.path.insert(0,'/home/user/swb-ai/selfplay/season11/second')
import fit; from second_patch import patch
KD=fit.KD; n,cls,name=sys.argv[1],int(sys.argv[2]),sys.argv[3]
A=[x for f in sorted(glob.glob(f'ro/{n}_*.pkl')) for x in pickle.load(open(f,'rb'))]; X=np.concatenate([a[0] for a in A]); gi=torch.tensor(np.repeat(np.arange(len(A)),[len(a[0]) for a in A])); t=torch.tensor(np.concatenate([a[2].mean(1) for a in A])).float()
h=fit.feats(X); U=fit.basis(h); p=fit.proj(h,U); z0=(h*fit.V).sum(-1)+fit.VB; N=len(A); cnt=torch.bincount(gi).float()
cen=lambda v: v-(torch.zeros(N).index_add(0,gi,v)/cnt)[gi]
game=np.unique([a[3] for a in A],return_inverse=True)[1]; fold=np.random.RandomState(0).randint(0,5,game.max()+1)[game]; fr=torch.tensor(fold)[gi]; pc=p-p.mean(0)
def train(m,l2,it=250):
    d=torch.zeros(2,KD,requires_grad=True); o=torch.optim.Adam([d],lr=.01); T=cen(t)[m]
    zz=torch.zeros(2)
    for _ in range(it):
        v=torch.zeros(len(t)); v=v.masked_scatter(m,-fit.val2(z0[m],pc[m],d,zz)); l=((cen(v)[m]-T)**2).mean()+l2*(d**2).sum()
        o.zero_grad(); l.backward(); o.step()
    return d.detach()
def rep(v):
    s=cen(v); T=cen(t); g=[ (t[b][v[b].argmax()]-t[b].mean()).item() for b in groups]; return '組内相関%.3f 選んだ手の値(平均との差)%+.4f'%((s*T).sum()/((s*s).sum()*(T*T).sum())**.5,np.mean(g)),np.array(g)
off=np.concatenate([[0],np.cumsum(cnt.numpy().astype(int))]); groups=[slice(off[i],off[i+1]) for i in range(N)]
b,g0=rep(-fit.val2(z0,pc,torch.zeros(2,KD),torch.zeros(2))); print(n,N,'局面 元',b,'上限%+.4f'%np.mean([(t[q].max()-t[q].mean()).item() for q in groups]),flush=True)
for l2 in [float(x) for x in sys.argv[4].split(',')]:
    v=torch.zeros(len(t))
    for f in range(5): d=train(fr!=f,l2); e=fr==f; v[e]=-fit.val2(z0[e],pc[e],d,torch.zeros(2))
    r,g=rep(v); print(l2,r,'元との差%+.4f ±%.4f'%((g-g0).mean(),(g-g0).std()/N**.5),flush=True)
if len(sys.argv)>5:
    d=train(torch.ones(len(t),dtype=bool),float(sys.argv[5])); W=torch.stack([U[k]@d[k] for k in (0,1)]); b=-(p.mean(0)*d).sum(-1); patch(fit.BASE,f'/home/user/models/{name}.onnx',{cls:(W.numpy(),b.numpy())}); torch.save((W,b),name+'_fix.pt'); print('作成',name)
