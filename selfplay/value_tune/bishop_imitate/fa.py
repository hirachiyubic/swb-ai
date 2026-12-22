import json,collections
O=json.load(open('fid.json')); g=collections.defaultdict(list)
for k,d,n,b,f,s in O: g[(k,d if k in('play','evolve','super_evolve','activate') else k)].append(n)
for k,v in sorted(g.items(),key=lambda x:-len(x[1])): print(k[1][:28],'n',len(v),'一致',sum(x==0 for x in v),'対応なし',sum(x<0 for x in v),'差の中央',sorted(v)[len(v)//2],'最大',max(v))

def nz(i): return 'g%d'%i if i<92 else ('自' if (i-272)//16<5 else '敵')+'盤%d+%d'%((i-272)//16%5,(i-272)%16) if i<432 else '紋章%d+%d'%((i-432)//8,(i-432)%8)
import re
c=collections.defaultdict(collections.Counter)
for x in O:
    key=x[1] if x[0]!='attack' else 'attack'
    for i,a,b in x[3]: c[key][re.sub(r'盤\d','盤',nz(i))]+=1
for k,v in sorted(c.items(),key=lambda z:-sum(z[1].values()))[:25]: print(k,v.most_common(6))
