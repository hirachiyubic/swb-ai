# 上位ビショップの判断との一致率。cfg:model:alpha を並べる
import sys,os,json,gzip,glob,types,random,collections,ctypes as C,multiprocessing as mp,time
sys.modules['swb_core']=types.SimpleNamespace(load_bundle=lambda *a:None)
os.environ['SWBAI_BIN']='/home/user/b/bin/swbai'
sys.path[:0]=['/home/user/b/tools','/home/user/swb-ai/selfplay']
import numpy as np
lb={r['agentId']:r for r in json.load(open('/home/user/b/lb.json'))}
def conv(R,d,l,seat,dk):
    # 観戦データに無い「このターンに進化した」「エクストラPPを使った」をログから補う
    cv=R.convert_frame(d,l['seq'],seat,dk); S=('first','second'); tn=d['replayFrames'][l['seq']]['turnCount']
    for q in (0,1):
        P=cv['battle'][S[q]]
        for z in d['logs']:
            if z['seq']>=l['seq'] or z['seat']!=q: continue
            f=d['replayFrames'][z['seq']]; zt=f[S[q]]['turnCount']; now=f['turnCount']==tn and q==seat; s=z['description']
            if 'エクストラPP' in s:
                P['extraPpEarlyUsed' if zt<=5 else 'extraPpLateUsed']=True
                if now: P['extraPpUsedThisTurn']=True; P['extraPpSpentThisTurn']=True
            if now and ('を進化' in s or 'を超進化' in s): P['evolvedThisTurn']=True
            if now and 'でリーダーを攻撃' in s: P['attackedLeaderThisTurn']=True
    return cv
def dec(paths):
    import replay2data as R
    sp=R.Spec(); out=[]
    for p in paths:
        d=json.loads(gzip.open(p,'rt').read()); m=d['_m']; ids=[m['firstAgentId'],m['secondAgentId']]
        if ids[0] not in lb or ids[1] not in lb: continue
        dk=[lb[i]['deckCardIds'] for i in ids]; nm=R.H.name_map(d); seat=ids.index(m['_b']); T=collections.OrderedDict(); rng=random.Random(p)
        for l in d['logs']:
            if l['seat']==seat and l['actionType'] in('move','end_turn'): T.setdefault(d['replayFrames'][l['seq']]['turnCount'],[]).append(l)
        D=[(t,i) for t in T for i in range(len(T[t])) if len(T[t])>1 and not any('エクストラPP' in z['description'] for z in T[t])]
        for t,i in rng.sample(D,min(3,len(D))):
            K=[R.key_of_log(l['description'],nm) for l in T[t][i:]]
            if None in K or any(x is None for k in K for x in k): continue
            try: s=sp.build(conv(R,d,T[t][i],seat,dk))
            except Exception: continue
            if not s.startswith('{'): continue
            oc=int(collections.Counter(str(x)[3] for x in dk[1-seat] if str(x)[3]!='0').most_common(1)[0][0])
            out.append(dict(spec=s,keys=K,turn=t,oc=oc,od=dk[1-seat],who=lb[m['_b']]['name'],g=d['gameId'],win=m['winnerSeat']==seat))
    sp.p.kill(); return out
def act(j):
    import search_duel as D, replay2data as R
    global L,MS
    c,o=j; cfg,m,al,pm,pw=(c.split(':')+['',''])[:5]; import prior as PR
    if 'L' not in globals():
        L=D.load_lib('/home/user/swb-ai/native/bin/linux-x64/libswb_ffi.so'); L.swb_env_open.restype=C.c_void_p; L.swb_env_open.argtypes=[C.c_char_p]; L.swb_env_eval.restype=C.c_void_p; L.swb_env_eval.argtypes=[C.c_void_p]*3; PR.setup(L); MS={}
    if m not in MS: MS[m]=D.Model('/home/user/models/'+m+'.onnx',1)
    e=L.swb_env_open(o['spec'].encode())
    if not e: return None
    x=np.zeros(1792,np.uint8);mk=np.zeros(112,np.uint8);q=L.swb_env_eval(e,x.ctypes.data,mk.ctypes.data);A={z['action']:z['desc'] for z in json.loads(C.string_at(q).decode())};L.swb_free_string(q)
    if len(A)<2: L.swb_env_free(e); return None
    b=D.Bot(L,cfg,7,MS[m],float(al),o['oc'],o['od']); pm and PR.apply(L,b.t,e,pm,float(pw)); a=b.act(e); b.close(); L.swb_env_free(e)
    k=R.key_of_desc(A[a]); K=[tuple(z) for z in o['keys']]
    return [int(k in K),int(k==K[0]),k,K[0]]
if __name__=='__main__':
    sec=float(sys.argv[1]); cs=sys.argv[2:]
    with mp.get_context('spawn').Pool(int(os.environ.get('WK',4))) as P:
        if not os.path.exists('dec.json'):
            fs=[]
            for f in sorted(glob.glob('g/*.gz')):
                m=json.loads(gzip.open(f,'rt').read())['_m']
                if (m['firstAgentRating'] if m['firstAgentId']==m['_b'] else m['secondAgentRating'])>=1870: fs.append(f)
            random.Random(3).shuffle(fs); fs=fs[:400]; O=[x for y in P.map(dec,[fs[i::16] for i in range(16)],1) for x in y]; random.Random(2).shuffle(O); json.dump(O,open('dec.json','w'),ensure_ascii=False)
        O=json.load(open('dec.json')); t=time.time(); R=[]
        for r in P.imap(act,[(c,o) for o in O for c in cs]):
            R.append(r)
            if time.time()-t>sec: P.terminate(); break
    n=len(R)//len(cs); lab=os.environ.get('LAB'); json.dump([cs,R[:n*len(cs)]],open(f'agree_{lab or int(t)}.json','w'),ensure_ascii=False)
    for i,c in enumerate(cs):
        v=[r for r in R[i:n*len(cs):len(cs)] if r]; el=[r for r,o in zip(R[i:n*len(cs):len(cs)],O) if r and o['oc']==1]
        print(c,len(v),'手番内 %.1f%% 次の手 %.1f%% エルフ戦 %.1f%%(%d)'%(100*sum(r[0] for r in v)/len(v),100*sum(r[1] for r in v)/len(v),100*sum(r[0] for r in el)/max(1,len(el)),len(el)))
