import json,collections,numpy as np
G=[json.loads(l) for l in open('/home/user/w/an/games.jsonl')]
CN={1:"エルフ",2:"ロイヤル",3:"ウィッチ",4:"ドラゴン",5:"ナイトメア",6:"ビショップ",7:"ネメシス"}
D=[]  # 相手の番・自分の番の、形勢の変わり方
for a in G:
    T=collections.OrderedDict()
    for t in a['T']: T.setdefault(t['t'],[]).append(t)
    k=list(T); f=1. if a['win'] else -1.
    for i,t in enumerate(k):
        L=T[t]; e=L[-1]['v']; own=e-L[0]['v']; last=i==len(k)-1
        nx=T[k[i+1]][0]['v'] if not last else f
        if a['win'] and last: own=f-L[0]['v']; op=None
        else: op=nx-e
        H=[h for h in a['hist'] if h['totalTurns']==t+1 and h['seat']!=a['seat'] and h['actionType']=='move']
        D.append((a,t//2+1,own,op,H,last,e))
print('平均の動き（形勢 -1〜+1、勝率に直すと半分）')
for s in(0,1):
    for c in(None,7,5,6,3):
        q=[d for d in D if d[0]['seat']==s and(c is None or d[0]['cls']==c)]; n=len({d[0]['g'] for d in q}); o=[d[3] for d in q if d[3] is not None]
        print('後攻' if s else '先攻',CN.get(c,'全部'),n,'試合  1試合あたり 自分の番',round(sum(d[2] for d in q)/n,2),'相手の番',round(sum(o)/n,2))
for s in(0,1):
    print('後攻' if s else '先攻','番ごと 自分/相手',[(t,round(np.mean([d[2] for d in D if d[0]['seat']==s and d[1]==t]),3),round(np.mean([d[3] for d in D if d[0]['seat']==s and d[1]==t and d[3] is not None]),3)) for t in range(1,11)])
# 相手の札ごとに、その番の落ち込み
nm={}
for a in G:
    for h in a['hist']:
        if h.get('card') and 'をプレイ' in h['description']: nm[h['card']['cardId']]=h['description'].split('を')[0]
for s in(0,1):
    C=collections.defaultdict(list)
    for a,t,own,op,H,last,e in D:
        if a['seat']!=s or op is None: continue
        for c in {h['card']['cardId'] for h in H if h.get('moveKind','').startswith('Play') and h.get('card')}: C[c].append((op,t,a['win'],a['cls']))
    R=[(sum(x[0] for x in v),c,v) for c,v in C.items() if len(v)>=8]; R.sort(key=lambda x:x[0])
    print('後攻' if s else '先攻'); [print('  ',CN.get(v[0][3]),nm.get(c,c),'回',len(v),'平均の落ち込み',round(np.mean([x[0] for x in v]),2),'番',round(np.mean([x[1] for x in v]),1),'その試合の勝率',f'{np.mean([x[2] for x in v]):.0%}') for z,c,v in R[:14]]
