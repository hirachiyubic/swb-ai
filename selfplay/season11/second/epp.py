# 第10弾の上位の後攻：エクストラPPを初めて使ったターンと勝率（レートの期待との差）
import json,gzip,collections,multiprocessing as mp,numpy as np
def w(r):
    d=json.load(gzip.open(r[0],'rt')); F=d['replayFrames']; t=99
    for l in d['logs']:
        if l['seat']==1 and 'エクストラPP' in l['description']: t=min(t,F[l['seq']]['second']['turnCount'])
    end=F[-1]['second']['turnCount']
    return r[2][1],r[2][0],r[3][1],int(r[4]==1)-1/(1+10**((r[3][0]-r[3][1])/400)),t,end
if __name__=='__main__':
    Q=[r for r in json.load(open('idx.json')) if all(r[2]) and all(r[3]) and r[4] in (0,1) and r[3][1]>=1700]
    R=mp.Pool(2).map(w,Q,chunksize=50); json.dump(R,open('epp.json','w'))
    for c,n in ((5,'nm'),(2,'royal'),(0,'全クラス')):
        q=[r for r in R if not c or r[0]==c]; print(n,len(q),'平均%.3f'%np.mean([r[3] for r in q]))
        for t in list(range(1,9))+[99]:
            v=[r[3] for r in q if r[4]==t]; 
            if v: print('  ',t,len(v),'%.0f%%'%(100*len(v)/len(q)),'差%+.3f ±%.3f'%(np.mean(v),np.std(v)/len(v)**.5))
