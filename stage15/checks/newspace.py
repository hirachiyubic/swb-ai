import sys; sys.path.insert(0,'/root/work/code')
import torch
from card_net import deepen; import feats
o=torch.load('/root/work/old_full.pt',weights_only=False)
n=deepen(o['ck'],2)
torch.save({'args':n['args'],'features':o['ck']['model']['features']},'/root/work/code/space.pt')
from fastnet import *
sp=Space(n['args'],o['ck']['model']['features']); p=dict(o['plus']); w=p['critic.net.0.weight']
p['critic.net.0.weight']=torch.cat([w[:,:1792],torch.zeros(len(w),feats.N),w[:,1792:]],1)
G=sp.pack(n['model'],p); torch.save(G,'/root/work/g0.pt'); torch.save(n,'/root/work/deep0.pt'); print(sp.n,sp.n_net)
