import json,numpy as np
G=[json.loads(l) for l in open('/home/user/w/an/games.jsonl')]
for lab,R in(('ランクマ',[(a['seat'],a['cls'],float(a['win']),[(t['t'],t['v']) for t in a['T']]) for a in G]),('手元 相手v4',json.load(open('/home/user/w/an/sim_v4.json'))),('手元 相手専用',json.load(open('/home/user/w/an/sim_own.json')))):
    for s in(0,1):
        for c in(0,7):
            g=[r for r in R if r[0]==s and(c==0 or r[1]==c)]; o=[]
            for own in(1,3,5,7,9):
                k=2*(own-1)+s if lab=="ランクマ" else 2*own-1+s
                x=[(dict((t,v) for t,v in reversed(r[3])).get(k),r[2]) for r in g]; x=[z for z in x if z[0] is not None]
                if len(x)>=10: o.append(f"{own}番目 見込み{(np.mean([z[0] for z in x])+1)/2:.0%}/実際{np.mean([z[1] for z in x]):.0%}")
            print(lab,'後攻' if s else '先攻','対ネメシス' if c else '全部',len(g),' '.join(o))
r=json.load(open('/home/user/w/an/sim_v4.json'))[0]; print(r[3][:6])
