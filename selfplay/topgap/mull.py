import pickle,collections,math
exec(open('/home/user/w/an.py').read().split("print('件数'")[0])
nm={}
import json
for c in json.load(open('/home/user/swb-ai/data/cards.json')) if isinstance(json.load(open('/home/user/swb-ai/data/cards.json')),list) else []: nm[c.get('id') or c.get('cardId')]=c['name']
def tab(X):
    c=collections.defaultdict(lambda:[0,0])
    for r in X:
        if not r['mull']: continue
        h,k=collections.Counter(r['mull'][0]),collections.Counter(r['mull'][1])
        for x,n in h.items(): c[x][0]+=k[x]; c[x][1]+=n
    return c
for s in (0,1,None):
    a=tab([r for r in A if s is None or r['seat']==s]); b=tab([r for r in B if s is None or r['seat']==s]); c=tab([r for r in Ch if s is None or r['seat']==s])
    print('==',{0:'先攻',1:'後攻',None:'全体'}[s],'残す枚数 自分%.2f 上位%.2f 1位%.2f'%tuple(mean([len(r['mull'][1]) for r in X if r['mull'] and (s is None or r['seat']==s)]) for X in (A,B,Ch)))
    for x in sorted(b,key=lambda x:-abs(a[x][0]/max(1,a[x][1])-b[x][0]/max(1,b[x][1]))):
        if b[x][1]>=25 and a[x][1]>=10: print('  %s 自分%.2f(%d) 上位%.2f(%d) 1位%.2f(%d)'%(nm.get(x,x),a[x][0]/a[x][1],a[x][1],b[x][0]/b[x][1],b[x][1],c[x][0]/max(1,c[x][1]),c[x][1]))
# 上位の中で、BOT2の表と同じ残し方だったか
