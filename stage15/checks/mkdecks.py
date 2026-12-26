import json,random,collections
W='/root/work/'; I=json.load(open(W+'lb_all.json')); rng=random.Random(15)
C={'エルフ':1,'ロイヤル':2,'ウィッチ':3,'ドラゴン':4,'ナイトメア':5,'ビショップ':6,'ネメシス':7}
key=lambda ids:tuple(sorted(ids))
old=json.load(open('/mnt/project-files/cpu30m/code/decks14.json'))['decks']; held14=json.load(open('/mnt/project-files/cpu30m/code/held.json'))['decks']
hk={key(d['card_ids']) for d in held14}
u={}
for x in sorted(I,key=lambda x:-x['rating']): u.setdefault(key(x['deckCardIds']),x)
out,held=[],[dict(d,kind='held') for d in held14]
for cn,c in C.items():
    cur=[x for k,x in u.items() if C[x['deckClass']]==c and k not in hk]
    known={key(d['card_ids']) for d in old if d['class_id']==c}
    # 確認用：いままでの学習に無かったデッキを、クラスごとに 2 つ（ドラゴンは数が少ないので 1 つ）取っておく
    new=[x for x in cur if key(x['deckCardIds']) not in known and x['rating']>=1450]; h=rng.sample(new,1 if c==4 else 2); hs={key(x['deckCardIds']) for x in h}
    mk=lambda x,k,w:{'card_ids':sorted(x['deckCardIds']),'class_id':c,'class_name':cn,'agent':x['name'],'rating':x['rating'],'kind':k,'w':w}
    held+=[mk(x,'held',1) for x in h]
    cur=[x for x in cur if key(x['deckCardIds']) not in hs]; ck={key(x['deckCardIds']) for x in cur}
    a=[mk(x,'ranked',2.0 if x['rating']>=1600 else 1.0) for x in cur]     # いまのランキング 65%
    seen=set(ck)|hs; b=[]
    for d in old:                                                          # 前回の一覧（型・崩した形・前の弾）35%
        k=key(d['card_ids'])
        if d['class_id']==c and k not in seen: seen.add(k); b.append({k2:d[k2] for k2 in ('card_ids','class_id','class_name','agent','rating','kind')}|{'w':1.0})
    for g,share in ((a,.65),(b,.35)):
        s=sum(d['w'] for d in g)
        for d in g: d['w']=round(share*d['w']/s,6)
    out+=a+b; print(cn,'ランキング',len(a),'前回の一覧',len(b),'確認用',len(h),'（前は上位',len({key(d['card_ids']) for d in old if d['class_id']==c and d['kind']=='ranked'}),'種）')
json.dump({'source':'SV AiRENA season 11 leaderboard 2026-12-26 + decks14.json','decks':out},open(W+'code/decks15.json','w'),ensure_ascii=False)
json.dump({'decks':held},open(W+'code/held15.json','w'),ensure_ascii=False); print(len(out),len(held),collections.Counter(d['class_name'] for d in held))
