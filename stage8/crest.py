import json,glob,gzip,collections,re,multiprocessing as mp
def w(ps):
    N={};C=collections.Counter();dup=0;n=0
    for p in ps:
        z=json.loads(gzip.open(p,'rt').read())
        for f in z['replayFrames']:
            for h in('firstHand','secondHand'):
                for c in f[h] or []: N[re.sub(r'\(\d+/\d+\)$','',c['name'])]=c['cardId']
            for s in('first','second'):
                for c in f[s]['board']: N[re.sub(r'\(\d+/\d+\)$','',c['name'])]=c['cardId']
                k=[c['name'] for c in f[s].get('crests') or []]; n+=1; dup+=len(set(k))<len(k)
                for x in k: C[x]+=1
    return N,C,dup,n
if __name__=='__main__':
    fs=glob.glob('/tmp/lad/g/*.gz')
    with mp.Pool(4) as P: O=P.map(w,[fs[i::8] for i in range(8)])
    N={};C=collections.Counter()
    for a,b,_,_ in O: N.update(a);C+=b
    print('重複のある側',sum(o[2] for o in O),'/',sum(o[3] for o in O))
    lb=json.load(open('/tmp/lad/lb.json')); print(str(lb[0].get('deckCards'))[:200])
    for r in lb:
        for c in r.get('deckCards') or []:
            if isinstance(c,dict) and c.get('name'): N[c['name']]=c.get('cardId') or c.get('id')
    B=json.load(open('/home/user/swb-ai/data/swb_bundle.json')); src={}
    for e in B['emblem_defs']:
        e=e[1]; once=[i for i,t in enumerate(e['triggers']) if t.get('once_per_turn')]; src[e['source_card_id']]=dict(id=e['emblem_id'],kind='emblem',**({'once':once} if once else {}))
    for f in B['faith_defs']:
        f=f[1] if isinstance(f,list) else f; src[f['source_card_id']]=dict(id=f['faith_id'],kind='faith')
    R={n:dict(card=i,**src[i]) for n,i in sorted(N.items(),key=lambda x:x[1] or 0) if i in src}
    json.dump(R,open('/home/user/swb-ai/data/crests.json','w'),ensure_ascii=False,indent=1); print(len(R),'/',len(src))
    st=lambda n:re.sub(r'^(クレスト：|信仰：)+','',n); print('対応できない紋章',{n:c for n,c in C.items() if st(n) not in R},'合計',sum(C.values()))
