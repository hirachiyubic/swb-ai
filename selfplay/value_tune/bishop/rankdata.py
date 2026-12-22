# 上手いナイトメア（レート1750以上）の1ターンを局面の上で再現し、同じ出発点からの別の打ち方（探索・ランダム混じり）の結果と組にする
import json,gzip,glob,os,sys,collections,random,re,multiprocessing as mp,numpy as np
sys.path.insert(0,'/home/user/swb-ai/selfplay/replays')
C=json.load(open('/home/user/loopb/agent_decks.json'))
MINR=float(os.environ.get('MINR',1700)); OPP=os.environ.get('OPP')
def bsum(P): return sorted((c['cardId'],c['attack'] or 0,c['defense'] or 0) for c in P['board'])
def work(paths):
    import replay2data as R, swb_core as sc
    st=collections.Counter(); sp=R.Spec(); out=[]; T=[sc.Teacher(1,4,1),sc.Teacher(1,2,2)]
    J=lambda g,a: json.loads(sc.describe_action(g,a))
    def dist(g,seat,f):  # 実際の次の盤面との違い（体力と盤面の札）
        v=sc.summary(g)['players']; d=0
        for s in (0,1):
            P=f['first' if s==0 else 'second']; q=v[s]; d+=min(abs(q['hp']-P['life']),4)
            a=collections.Counter((c['card'],c.get('atk',0) or 0,c.get('hp',0) or 0) for c in q['board']); b=collections.Counter(bsum(P)); d+=sum(((a-b)+(b-a)).values())
        return d
    def finish(g,seat,rng,nr,tch):
        n=0
        while not g.terminated and g.decision_player==seat and n<60:
            acts=g.legal_actions(); a=rng.choice(acts) if nr>0 else tch.act(g); nr-=1; g.step(a); n+=1
        return g
    for p in paths:
        try: d=json.load(gzip.open(p,'rt'))
        except Exception: continue
        m=R.H.name_map(d); mt=d['_meta']; dk=[C.get(mt['firstAgentId']),C.get(mt['secondAgentId'])]
        if None in dk: continue
        for seat in (0,1):
            nmk=collections.Counter(str(x)[3] for x in dk[seat] if str(x)[3]!='0').most_common(1)[0][0]
            if nmk!='6' or (d['firstAgentRating' if seat==0 else 'secondAgentRating'] or 0)<MINR: continue
            o=collections.Counter(str(x)[3] for x in dk[1-seat] if str(x)[3]!='0').most_common(1)[0][0]
            if OPP and (o!=OPP or d['winnerSeat'] not in (('first','second')[seat],seat)): continue   # OPP指定時は、その相手に勝った試合だけ
            turns=collections.OrderedDict()
            for l in d['logs']:
                if l['seat']==seat and l['actionType'] in ('move','end_turn'): turns.setdefault(d['replayFrames'][l['seq']]['turnCount'],[]).append(l)
            for tn,ls in turns.items():
                if ls[-1]['actionType']!='end_turn' or len(ls)<2: st['skip']+=1; continue
                try: g0=sc.live_position(sp.build(R.convert_frame(d,ls[0]['seq'],seat,dk)))
                except Exception: st['build']+=1; continue
                try:
                    g=g0.clone_game(); ok=True
                    for l in ls:
                        want=R.key_of_log(l['description'],m); acts=g.legal_actions(); f=d['replayFrames'][l['seq']+1]
                        hit=[a for a in acts if R.key_of_desc(J(g,a))==want]
                        if not hit: ok=False; break
                        # 同名の候補と対象選びは、実際の次の盤面に一番近くなるものを選ぶ
                        best=None; fr=[]
                        for a in hit[:4]:
                            h=g.clone_game(); h.step(a); fr.append(h)
                        if l['actionType']=='end_turn': best=fr[0]; bd=0
                        else:
                            for _ in range(5):
                                nx=[]
                                for h in fr:
                                    if h.terminated or h.decision_player!=seat: nx.append(h); continue
                                    la=h.legal_actions()
                                    if la and all(J(h,a).get('type')=='choose' for a in la):
                                        for a in la[:10]: k=h.clone_game(); k.step(a); nx.append(k)
                                    else: nx.append(h)
                                fr=nx[:40]
                            sc_=[(dist(h,seat,f),i) for i,h in enumerate(fr)]; bd,i=min(sc_); best=fr[i]
                        st['step']+=1; st['exact']+=bd==0
                        if bd>6: ok=False; break
                        g=best
                        if g.terminated: ok=False; break
                    if not ok or g.decision_player==seat: st['replay_fail']+=1; continue
                    rng=random.Random(tn*7+seat); E=np.frombuffer(g.observation_v4(),np.uint8); N=[]
                    for nr,t in ((0,0),(0,1),(1,1),(2,1),(3,1),(99,1)):
                        h=finish(g0.clone_game(),seat,rng,nr,T[t])
                        if not h.terminated and h.decision_player!=seat: N.append(np.frombuffer(h.observation_v4(),np.uint8))
                    if len(N)>=5: out.append((np.stack([E]+(N+N[:1])[:6]),hash(d['gameId'])%10**9)); st['ok']+=1
                except Exception as e: st[repr(e)[:70]]+=1
    return out,st
if __name__=='__main__':
    fs=[f for f in sorted(glob.glob('/home/user/loopb/pub/*.gz'))]; random.Random(5).shuffle(fs); fs=fs[:int(sys.argv[1])]
    with mp.Pool(3) as P: res=P.map(work,[fs[i:i+8] for i in range(0,len(fs),8)],chunksize=1)
    S=collections.Counter(); O=[]
    for o,s in res: O+=o; S+=s
    print(dict(S))
    if O: np.savez_compressed(os.environ.get('RANK_OUT','/home/user/loopb/rank.npz'),x=np.stack([o[0] for o in O]),g=np.array([o[1] for o in O])); print(len(O))
