"""python ev.py a.pt b.pt 局数 種   先読みなし。a がナイトメア、b がランクマの相手 → 同じ種で席の中身を入れ替えた差も出す"""
import sys,json; sys.path[:0]=['/home/user/x/v4z','/home/user/x/v3z']
import torch; import train_token as T, tokennet as TN
from pathlib import Path
T.S15=Path('/home/user/x/v3z'); f=json.load(open('/home/user/x/v4z/focus_nightmare.json')); torch.set_num_threads(int(sys.argv[5]) if len(sys.argv)>5 else 4)
import swb_core; swb_core.load_bundle('/home/user/x/v3z/bundle.json')
L=lambda p:T.Tok(TN.load(torch.load(p,map_location='cpu',weights_only=False)).eval(),torch.device('cpu'),lambda:torch.autocast('cpu',dtype=torch.bfloat16),128)
a,b=L(sys.argv[1]),L(sys.argv[2]); n=int(sys.argv[3]); sd=int(sys.argv[4])
x=T.duel(a,b,torch.device('cpu'),n,sd,1,f); print(json.dumps(dict(a=sys.argv[1],b=sys.argv[2],n=n,seed=sd,win=x['win'],se=x['se'],first=x['first'],second=x['second'],by=x['by_class']),ensure_ascii=False))
