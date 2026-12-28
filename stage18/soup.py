"""いくつかのモデルの重みの単純平均を作る。 python -B soup.py OUT.pt A.pt B.pt ..."""
import sys

from common import *  # noqa: E402,F403
from tokennet import ckpt  # noqa: E402

nets = [net_of(p) for p in sys.argv[2:]]
v = torch.stack([pack(n) for n in nets]).mean(0)
unpack(v, nets[0])
torch.save(ckpt(nets[0], count={}), sys.argv[1])
