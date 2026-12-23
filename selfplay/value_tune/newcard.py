# newcard.py ログ…：先後と、相手が新カード（カード表にない札）を使っていたかで勝敗を分ける
import re,sys,collections
for f in sys.argv[1:]:
    g={};cur=None;c=collections.defaultdict(lambda:[0,0])
    for l in open(f,errors='replace'):
        if m:=re.search(r'対局開始 game=(\S+) seat=(\d)',l): cur=m[1]; g.setdefault(cur,[int(m[2]),False])
        elif '知らないカード' in l and cur: g[cur][1]=True
        elif (m:=re.search(r'\] (win|loss|draw) vs .* game=(\S+)',l)) and m[2] in g:
            s,n=g[m[2]]
            for k in ('先攻後攻'[s*2:s*2+2],'新カードあり' if n else '新カードなし','先攻後攻'[s*2:s*2+2]+('・新あり' if n else '・新なし')): c[k][0]+=m[1]=='win'; c[k][1]+=1
    print(f.split('/')[-1],{k:'%d/%d'%tuple(v) for k,v in c.items()})
