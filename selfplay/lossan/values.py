import glob,gzip,json,numpy as np,collections,pickle,onnxruntime as ort
s=ort.InferenceSession('/home/user/models/m3.onnx'); AD=json.load(open('/home/user/loop/agent_decks.json'))
CL=' エルフ ロイヤル ウィッチ ドラゴン ナイトメア ビショップ ネメシス'.split(' ')
R=[]
for f in glob.glob('/home/user/loop/data5/*.npz'):
    z=np.load(f); d=json.load(gzip.open(f.replace('data5','g5').replace('.npz','.json.gz'),'rt')); m=z['meta']
    v=np.tanh(s.run(['value'],{'obs':z['obs'].astype(np.float32)})[0].ravel()); us=m[:,2]==1; v=np.where(us,v,-v)
    a,b=('first','second') if d['_us']==0 else ('second','first'); oid=d['_meta'][b+'AgentId']
    c=collections.Counter(str(x)[3] for x in AD.get(oid,[0]*4+[10001]) if str(x)[3:4] not in('0','')).most_common(1); c=int(c[0][0]) if c else 0
    R.append(dict(id=d['gameId'],seat=d['_us'],win=int(d['_meta']['winnerSeat']==d['_us']),cls=c,t=d['_meta']['finishedAt'],Ro=d[b+'AgentRating'],R=d[a+'AgentRating'],opp=d[b+'AgentName'],m=m,v=v,us=us,last=d['logs'][-1]['seat']==d['_us']))
pickle.dump(R,open('/tmp/R.pkl','wb')); mean=lambda x:np.mean(x) if len(x) else float('nan')
print('局',len(R),'勝',sum(r['win'] for r in R))
def exp(r): return 1/(1+10**((r['Ro']-r['R'])/400))
for s_ in(0,1): 
    X=[r for r in R if r['seat']==s_]; print('先攻後攻'[s_*2:s_*2+2],len(X),'勝率%.2f 期待%.2f'%(mean([r['win'] for r in X]),mean([exp(r) for r in X])))
    for c in range(1,8):
        Y=[r for r in X if r['cls']==c]
        if Y: print('  ',CL[c],len(Y),'勝%d 期待%.1f'%(sum(r['win'] for r in Y),sum(exp(r) for r in Y)))
# 値の推移：自分ターン中の変化と相手ターン中の変化
for w in(1,0):
  for s_ in(0,1):
    O=collections.defaultdict(list);P=collections.defaultdict(list);V=collections.defaultdict(list)
    for r in R:
        if r['win']!=w or r['seat']!=s_: continue
        for i in range(len(r['v'])):
            t=(r['m'][i][3]+1)//2
            if r['us'][i]: V[t].append(r['v'][i])
            if i+1<len(r['v']): (O if r['us'][i] else P)[t].append(r['v'][i+1]-r['v'][i])
    print('勝' if w else '負','先後'[s_],'自T開始値',{t:round(mean(V[t]),2) for t in range(1,11)}); print('   自分の手番中',{t:round(mean(O[t]),2) for t in range(1,11)},'\n   相手の手番中',{t:round(mean(P[t]),2) for t in range(1,11)})
L=[r for r in R if not r['win']]
def lead(r):
    k=[i for i in range(len(r['v'])) if r['us'][i] and r['v'][i]>0.2]; return (r['m'][k[-1]][3]+1)//2 if k else 0
print('最後に優勢(>0.2)だった自分のターン',sorted(collections.Counter(lead(r) for r in L).items()))
print('負けで一度も優勢なし',mean([lead(r)==0 for r in L]),'最高値>0.5だった負け',mean([max(r['v'][r['us']],default=-1)>.5 for r in L]))
fin=[(r['v'][r['us']][-1]) for r in L]; print('最後の自分ターン開始の値 分布',np.histogram(fin,[-1,-.8,-.5,-.2,.2,.5,1])[0]); print('負け: 相手ターンに終わった',mean([not r['last'] for r in L]))
