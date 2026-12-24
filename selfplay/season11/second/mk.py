import sys,pickle,torch; sys.path.insert(0,'/home/user/swb-ai/selfplay/season11/second')
from second_patch import patch; import fit
n,cls,l2=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); D=fit.load(n); A,X,z0,p,U,win,w,g,df=D; d,b=fit.fit(z0,p,win,w,df,l2)
W=torch.stack([U[k]@d[k] for k in (0,1)]); torch.save((W,b),f'{n}_fix.pt')
for t,s in (('f',1.),('h',.5)): patch(fit.BASE,f'/home/user/models/sec_{n}_{t}.onnx',{cls:(W.numpy()*s,b.numpy()*s)})
print(len(A),fit.rep(fit.val2(z0,p,d,b),win,df))
