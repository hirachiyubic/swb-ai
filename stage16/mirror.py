# 最終版v4・ナイトメアの全ランクマで、相手クラス/型ごとの成績と、同キャラ戦の一覧
import re,glob,json,collections,sys
K=json.load(open('/home/user/w/src/data/cards.json')); K=K if isinstance(K,dict) else {}
nm=lambda c:(K.get(str(c)) or {}).get('name',str(c)) if isinstance(K.get(str(c)),dict) else str(c)
C=collections.defaultdict(lambda:[0,0]); M=[]; seat=collections.defaultdict(lambda:[0,0]);my=None
for r,ns in(('rv_v4_swap',('nm1','nm2')),('rv_nem_plus_nm',('nm2',)),('rv',('nm1','nm2'))):
  for n in ns:
    t=open(f'{r}/{n}/log',errors='replace').read()
    ra={g:int(x) for g,x in re.findall(r'対局開始 game=(\S+) .*?\((\d+)\) rated',t)}
    for o,v,tn,g in re.findall(r'^\S+ \[1/1\] (\w+) vs (.*?) turns=(\d+) game=(\S+)',t,re.M):
        s=json.loads(open(f'{r}/{n}/states/{g}.jsonl').readline()); a,z=('first','second') if s['yourSeat']==0 else('second','first')
        d=collections.Counter(x['cardId'] for x in s['battle'][z]['initialDeck']); my=collections.Counter(x['cardId'] for x in s['battle'][a]['initialDeck'])
        c=collections.Counter((x//10000)%10 for x in d.elements()); c.pop(0,None); k=c.most_common(1)[0][0]
        C[r,k][o!='win']+=1
        if k==5: same=sum((d&my).values()); M.append((r,o,v,int(tn),s['yourSeat'],ra.get(g),same,d))
print({k:v for k,v in C.items()})
T=collections.defaultdict(lambda:[0,0]); 
for r,o,v,tn,st,rt,same,d in M:
    print(r[:8],o,v[:24],tn,'先攻' if st==0 else '後攻',rt,'同じ札',same); T['同型' if same>=25 else '別型'][o!='win']+=1; T['先攻' if st==0 else '後攻'][o!='win']+=1
print(dict(T))
L=sum((x[7] for x in M if x[6]<25),collections.Counter()); print('別型の札',[(nm(c),n) for c,n in (L-collections.Counter({c:99 for c in my})).most_common(14)])
N6=collections.Counter(json.load(open('/tmp/t17/focus_nightmare6.json'))['card_ids'])
print('別型とColabの40枚の重なり',collections.Counter((x[2][:18],sum((x[7]&N6).values()),x[1]) for x in M if x[6]<25))
