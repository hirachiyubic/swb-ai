# 上位の判断を (局面spec, その手番で以後に打った手の集合) として保存
import sys,os,json,gzip,glob,types,collections,random,multiprocessing as mp
sys.modules['swb_core']=types.SimpleNamespace(load_bundle=lambda *a:None)
os.environ['SWBAI_BIN']='/home/user/swb-ai/csharp/src/SwbAi.Cli/bin/Release/net8.0/swbai'
sys.path[:0]=['/tmp/lad/tools']
lb={r['agentId']:r for r in json.load(open('/tmp/lad/lb.json'))}
sim={s[3]:s for s in json.load(open('/tmp/lad/sim.json')) if s[0]>=1930 and s[1]>=38}
def work(paths):
    import replay2data as R
    sp=R.Spec(); out=[]; rng=random.Random(paths[0])
    for p in paths:
        d=json.loads(gzip.open(p,'rt').read()); m=d['_m']; ids=[m['firstAgentId'],m['secondAgentId']]
        if ids[0] not in lb or ids[1] not in lb: continue
        dk=[lb[i]['deckCardIds'] for i in ids]; nm=R.H.name_map(d)
        for seat in(0,1):
            if ids[seat] not in sim: continue
            T=collections.OrderedDict()
            for l in d['logs']:
                if l['seat']==seat and l['actionType'] in('move','end_turn'): T.setdefault(d['replayFrames'][l['seq']]['turnCount'],[]).append(l)
            D=[(t,i) for t in T for i in range(len(T[t])) if len(T[t])>1]
            for t,i in rng.sample(D,min(5,len(D))):
                K=[R.key_of_log(l['description'],nm) for l in T[t][i:]]
                if None in K or any(x is None for k in K for x in k): continue
                l=T[t][i]
                try:
                    cv=R.convert_frame(d,l['seq'],seat,dk)
                    for q in (0,1):
                        P=cv['battle'][('first','second')[q]]
                        for z in d['logs']:
                            if z['seq']<l['seq'] and z['seat']==q and 'エクストラPP' in z['description']:
                                zt=d['replayFrames'][z['seq']][('first','second')[q]]['turnCount']
                                P['extraPpEarlyUsed' if zt<=5 else 'extraPpLateUsed']=True
                                if zt==t and q==seat: P['extraPpUsedThisTurn']=True; P['extraPpSpentThisTurn']=True
                    s=sp.build(cv)
                except Exception: continue
                if not s.startswith('{'): continue
                oc=collections.Counter(str(x)[3] for x in dk[1-seat] if str(x)[3]!='0').most_common(1)[0][0]
                out.append(dict(xp=any('エクストラPP' in z['description'] for z in T[t][i:]),x0='エクストラPP' in l['description'],spec=s,keys=K,who=sim[ids[seat]][2],turn=t,oc=int(oc),od=dk[1-seat],win=m['winnerSeat']==seat,g=d['gameId']))
    return out
if __name__=='__main__':
    fs=glob.glob('/tmp/lad/g/*.gz'); random.Random(1).shuffle(fs)
    ok=[]
    for f in fs:
        z=gzip.open(f,'rt').read()[-6000:]
        if any(a in z for a in sim): ok.append(f)
        if len(ok)>=int(sys.argv[1]): break
    with mp.get_context('spawn').Pool(3) as P: O=[x for y in P.imap_unordered(work,[ok[i:i+10] for i in range(0,len(ok),10)]) for x in y]
    random.Random(2).shuffle(O); json.dump(O,open('/tmp/lad/dec.json','w'),ensure_ascii=False)
    print(len(O),collections.Counter(o['who'] for o in O)); print(O[0]['keys'],O[0]['spec'][:100])
