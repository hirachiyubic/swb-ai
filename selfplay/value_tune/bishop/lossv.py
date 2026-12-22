# 自分の試合ごとに、元のモデルの勝ち予測の推移と結果を並べる（どこで見誤ったか）
from exp4 import *
X,M,g,cl,info=load(); n=Net(BASE); v=np.tanh(pred(n,X))
for i in sorted(range(len(info)),key=lambda i:info[i][2]):
    k=(g==i)&(M[:,2]==1); d=json.load(gzip.open(f'/home/user/loopb/games/{info[i][0]}.json.gz','rt')); o=d['secondAgentName' if d['_us']==0 else 'firstAgentName'][:18]; r=d['secondAgentRating' if d['_us']==0 else 'firstAgentRating']
    print('勝' if M[k][0,1]>0 else '負',CLS[info[i][3]][:3],o,r,'先' if d['_us']==0 else '後',' '.join(f'{(q+1)*50:.0f}' for q in v[k]),'| 体力',' '.join(f'{a}/{b}' for a,b in M[k][:,4:6]))
