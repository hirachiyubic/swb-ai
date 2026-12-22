# 上位ビショップの一手ごとの (観測, 合法手, 実際の手)。y=(対局, ターン, 相手クラス, 勝ち, レート, 種類)
from agree import *
def work(a):
    paths,t1=a
    import search_duel as D, replay2data as R
    L=D.load_lib('/home/user/swb-ai/native/swb_ffi/target/release/libswb_ffi.so'); L.swb_env_open.restype=C.c_void_p; L.swb_env_open.argtypes=[C.c_char_p]; L.swb_env_eval.restype=C.c_void_p; L.swb_env_eval.argtypes=[C.c_void_p]*3
    sp=R.Spec(); X=[];Y=[];err=0
    for p in paths:
        if time.time()>t1: break
        d=json.loads(gzip.open(p,'rt').read()); m=d['_m']; ids=[m['firstAgentId'],m['secondAgentId']]
        if ids[0] not in lb or ids[1] not in lb: continue
        dk=[lb[i]['deckCardIds'] for i in ids]; nm=R.H.name_map(d); seat=ids.index(m['_b']); rt=m['firstAgentRating'] if seat==0 else m['secondAgentRating']
        oc=int(collections.Counter(str(x)[3] for x in dk[1-seat] if str(x)[3]!='0').most_common(1)[0][0])
        for l in d['logs']:
            if l['seat']!=seat or l['actionType'] not in('move','end_turn'): continue
            want=R.key_of_log(l['description'],nm)
            if want is None or None in want: err+=1; continue
            try:
                s=sp.build(conv(R,d,l,seat,dk)); e=L.swb_env_open(s.encode())
                if not e: err+=1; continue
                o=np.zeros(1792,np.uint8);mk=np.zeros(112,np.uint8);q=L.swb_env_eval(e,o.ctypes.data,mk.ctypes.data);A=json.loads(C.string_at(q).decode());L.swb_free_string(q);L.swb_env_free(e)
            except Exception: err+=1; continue
            hit=[z['action'] for z in A if R.key_of_desc(z['desc'])==want]
            if 'エクストラPP' in l['description']: hit=[z['action'] for z in A if z['desc'].get('type')=='use_extra_pp'] or hit
            if not hit: err+=1; continue
            if len(A)<2: continue
            lab=np.zeros(112,np.uint8); lab[hit]=1; X.append(np.concatenate([o,mk,lab])); Y.append((int(d['gameId'][:7],16),d['replayFrames'][l['seq']]['turnCount'],oc,m['winnerSeat']==seat,rt or 0,l['actionType']=='end_turn'))
    sp.p.kill(); return np.array(X,np.uint8),np.array(Y,np.int64),err
if __name__=='__main__':
    used={o['g'] for o in json.load(open('dec.json'))}; fs=[f for f in sorted(glob.glob('g/*.gz')) if os.path.basename(f)[:-3] not in used]; random.Random(1).shuffle(fs); t=time.time()
    with mp.get_context('spawn').Pool(4) as P: r=P.map(work,[(fs[i::16],t+float(sys.argv[1])) for i in range(16)],1)
    X=np.concatenate([z[0] for z in r if len(z[0])]);Y=np.concatenate([z[1] for z in r if len(z[0])]); np.savez('pd.npz',X=X,Y=Y); print(X.shape,'失敗',sum(z[2] for z in r),'局',len(set(Y[:,0])),'%.0f秒'%(time.time()-t))
