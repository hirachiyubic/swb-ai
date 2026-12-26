import sys; sys.path.insert(0,'/root/work/code')
from fduel import *; from share import write_bin
R=Path('/root/work/rel/run'); g=torch.load('/root/work/g0.pt'); (R/'steps').mkdir(exist_ok=True); torch.save(sp.ckpt(g,games=0),R/'steps'/'step_0.00M.pt')
# 過去の自分：番号 0 が 1 億局モデル。途中のモデルも入れる（番号は、まとめ役が付ける番号とぶつからないよう 900000 から）
for i,k in enumerate(('35.21','50.13','65.13','80.18','90.15')): write_bin(R/'pool'/f'p{900000+i}.bin',vec_of(f'/mnt/project-files/cpu30m/run50c/steps/step_{k}M.pt'),True,games=0)
