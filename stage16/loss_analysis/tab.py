import json,numpy as np,math,collections
G=[json.loads(l) for l in open('/home/user/w/an/games.jsonl')]; CN={1:"エルフ",2:"ロイヤル",3:"ウィッチ",4:"ドラゴン",5:"ナイトメア",6:"ビショップ",7:"ネメシス"}
S={k:json.load(open(f'/home/user/w/an/sim_{k}.json')) for k in('v4','own')}
f=lambda y:f'{np.mean(y):.0%}({len(y)})' if len(y) else '-'
for c in CN:
    a=[g['win'] for g in G if g['cls']==c]; p=np.mean([r[2] for r in S['v4'] if r[1]==c]); z=(np.mean(a)-p)/math.sqrt(p*(1-p)/len(a))
    print(CN[c],'ランクマ',f(a),'手元v4',f([r[2] for r in S['v4'] if r[1]==c]),'専用',f([r[2] for r in S['own'] if r[1]==c]),'z',round(z,1),'| 席別 先攻 ランクマ',f([g['win'] for g in G if g['cls']==c and g['seat']==0]),'v4',f([r[2] for r in S['v4'] if r[1]==c and r[0]==0]),'専用',f([r[2] for r in S['own'] if r[1]==c and r[0]==0]),'後攻',f([g['win'] for g in G if g['cls']==c and g['seat']==1]),'v4',f([r[2] for r in S['v4'] if r[1]==c and r[0]==1]),'専用',f([r[2] for r in S['own'] if r[1]==c and r[0]==1]))
nm={}
for a in G:
    for h in a['hist']:
        if h.get('card') and 'をプレイ' in h['description']: nm[h['card']['cardId']]=h['description'].split('を')[0]
W=[a for a in G if a['cls']==3]; ch=[k for k,v in nm.items() if 'キマイラ' in v]; print('キマイラ',ch)
for a in W: print('先' if a['seat']==0 else '後','勝' if a['win'] else '負','相手',a['opp'][:18],a['rate'],'キマイラ',sum(a['deck'].count(k) for k in ch),'番',a['T'][-1]['t']//2+1,'体力',a['T'][-1]['hp'],'見込み',round((a['T'][-1]['v']+1)/2,2))
# ネメシスの相手：同じ相手に偏っていないか
print(collections.Counter((a['opp'][:16],a['win']) for a in G if a['cls']==7 and a['seat']==1).most_common(14))
