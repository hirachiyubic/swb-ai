import sys; sys.path.insert(0,'/mnt/project-files/cpu30m/code')
import torch
from fastnet import *; from share import newest
from pathlib import Path
b=torch.load(HERE/'space.pt',weights_only=False); sp=Space(b['args'],b['features'])
no,h,G=newest(Path('/mnt/project-files/cpu30m/run50c/global'),'g'); v=sp.views(G); print(no,h['games'],sp.args)
plus={k:v[k].clone() for k,_ in sp.plus}
for k in ('critic.net.0.weight',): w=torch.zeros_like(plus[k]); w[:,sp.perm[k]]=plus[k]; plus[k]=w
torch.save({'ck':sp.ckpt(G),'plus':plus,'head':h},'/root/work/old_full.pt')
