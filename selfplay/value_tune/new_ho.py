# 前回の学習に使っていない新しい自分の試合だけで比べる（紋章あり・なし）
from exp4 import *
old={os.path.basename(f) for f in glob.glob('/home/user/loop/data/*.npz')}
X,M,g,cl,info=load('data_c'); new=np.array([i[0]+'.npz' not in old for i in info]); k=new[g]; print('新しい局',new.sum(),'局面',k.sum())
for f in sys.argv[1:]: print(f[-14:],['%.4f'%v for v in met(pred(Net(f),X[k]),M[k,1],cl[k],M[k])])
for c in '1234567':
    q=k&(cl==c)&(M[:,2]==1)
    if q.sum(): print(CLS[c],q.sum(),'結果%.2f'%M[q,1].mean(),'予測',['%.2f'%np.tanh(pred(Net(f),X[q])).mean() for f in sys.argv[1:]])
