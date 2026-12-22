# xseat.py 種… : ALTの結果を席と相手クラスで分け、最初の設定と比べる
import json,sys,random,collections
D=json.load(open('/home/user/loop/agent_decks.json')); T=collections.defaultdict(lambda:[0]*9)
for s in sys.argv[1:]:
    try: cs,R=json.load(open(f'/home/user/loop/xd_{s}_A.json'))
    except Exception: continue
    k=len(cs)
    for p in range(len(R)//k):
        key='後攻' if (int(s)*10000+p)&1 else '先攻'
        T[key][0]+=1
        for i in range(k): T[key][i+1]+=R[p*k+i][0]
print(cs); [print(a,v) for a,v in T.items()]
