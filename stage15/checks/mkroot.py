import sys,json; sys.path.insert(0,'/root/work/code')
from pathlib import Path; import torch
from share import *; from fastnet import *
root=Path(sys.argv[1]); C=json.loads(sys.argv[2]); b=torch.load(HERE/'space.pt',weights_only=False); sp=Space(b['args'],b['features'])
G=torch.load('/root/work/g0.pt'); write_json(root/'config.json',C)
write_bin(root/'global'/'g000000.bin',G,False,games=0,used={},seen={}); write_bin(root/'pool'/'p000000.bin',G[:sp.n_net],True,games=0)
