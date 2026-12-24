# 公開対局から、レート下限以上の席の一手ごとに (観測, 合法手, 実際の手, 勝敗) を作る（全クラス）
#   pd_all.py 出力.npz 秒 レート下限 フォルダ…    カード番号つきの順位表は /home/user/n/lb.json（collect.py で集めた棋譜なら、その出力フォルダを COL に渡す）
import sys,os,json,gzip,glob,types,random,collections,ctypes as C,multiprocessing as mp,time
sys.modules['swb_core']=types.SimpleNamespace(load_bundle=lambda *a:None)
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),'..','..')); sys.path[:0]=[ROOT+'/selfplay/replays',ROOT+'/selfplay']
import numpy as np
LIB=os.environ.get('LIB',ROOT+'/native/bin/linux-x64/libswb_ffi.so')
def cls(d): return int(collections.Counter(str(x)[3] for x in d if str(x)[3]!='0').most_common(1)[0][0])
def conv(R,d,l,seat,dk):
    """convert_frame に、観戦データに無い「このターンに進化した」「エクストラPPを使った」をログから補う"""
    cv=R.convert_frame(d,l['seq'],seat,dk); S=('first','second'); tn=d['replayFrames'][l['seq']]['turnCount']
    for z in d['logs']:
        if z['seq']>=l['seq'] or z['seat'] not in(0,1): continue
        q=z['seat']; s=z['description']
        if not('エクストラPP' in s or '進化' in s or 'リーダーを攻撃' in s): continue
        P=cv['battle'][S[q]]; f=d['replayFrames'][z['seq']]; now=f['turnCount']==tn and q==seat
        if 'エクストラPP' in s:
            P['extraPpEarlyUsed' if f[S[q]]['turnCount']<=5 else 'extraPpLateUsed']=True
            if now: P['extraPpUsedThisTurn']=True; P['extraPpSpentThisTurn']=True
        if now and ('を進化' in s or 'を超進化' in s): P['evolvedThisTurn']=True
        if now and 'でリーダーを攻撃' in s: P['attackedLeaderThisTurn']=True
    return cv
def work(a):
    paths,t1,lo=a
    import search_duel as D, replay2data as R
    col=os.environ.get('COL')  # collect.py の出力フォルダ。あればその meta.json と decks.json を使う
    if col: lb=json.load(open(col+'/decks.json')); meta={g['gameId']:g for g in json.load(open(col+'/meta.json'))}
    else: lb={r['agentId']:r['deckCardIds'] for r in json.load(open('/home/user/n/lb.json')) if r.get('deckCardIds')}
    L=D.load_lib(LIB); L.swb_env_open.restype=C.c_void_p; L.swb_env_open.argtypes=[C.c_char_p]; L.swb_env_eval.restype=C.c_void_p; L.swb_env_eval.argtypes=[C.c_void_p]*3
    sp=R.Spec(); X=[]; Y=[]; err=collections.Counter()
    for p in paths:
        if time.time()>t1: break
        try: d=json.loads(gzip.open(p,'rt').read())
        except Exception: err['read']+=1; continue
        m=d['_m'] if '_m' in d else meta[d['gameId']]; ids=[m['firstAgentId'],m['secondAgentId']]
        if ids[0] not in lb or ids[1] not in lb: err['deck']+=1; continue
        dk=[lb[i] for i in ids]; nm=R.H.name_map(d); rt=[m['firstAgentRating'] or 0,m['secondAgentRating'] or 0]; c=[cls(x) for x in dk]
        for l in d['logs']:
            s=l['seat']
            if l['actionType'] not in('move','end_turn') or s not in(0,1) or rt[s]<lo: continue
            want=R.key_of_log(l['description'],nm)
            if want is None or None in want: err['key']+=1; continue
            try:
                e=L.swb_env_open(sp.build(conv(R,d,l,s,dk)).encode())
                if not e: err['open']+=1; continue
                o=np.zeros(1792,np.uint8); mk=np.zeros(112,np.uint8); q=L.swb_env_eval(e,o.ctypes.data,mk.ctypes.data); A=json.loads(C.string_at(q).decode()); L.swb_free_string(q); L.swb_env_free(e)
            except Exception as x: err[repr(x)[:60]]+=1; continue
            hit=[z['action'] for z in A if R.key_of_desc(z['desc'])==want]
            if 'エクストラPP' in l['description']: hit=[z['action'] for z in A if z['desc'].get('type')=='use_extra_pp'] or hit
            if not hit: err['nomatch']+=1; continue
            lab=np.zeros(112,np.uint8); lab[hit]=1; w=m['winnerSeat']
            X.append(np.concatenate([o,np.packbits(mk),np.packbits(lab)])); Y.append((int(d['gameId'][:7],16),d['replayFrames'][l['seq']][('first','second')[s]]['turnCount'],c[s],c[1-s],s,0 if w not in(0,1) else (1 if w==s else -1),rt[s],rt[1-s],len(A)))
    sp.p.kill(); return np.array(X,np.uint8).reshape(-1,1820),np.array(Y,np.int32).reshape(-1,9),err
if __name__=='__main__':
    out,sec,lo=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); F=sorted(f for g in sys.argv[4:] for f in glob.glob(g+'/*.gz')); random.Random(1).shuffle(F); t=time.time(); W=int(os.environ.get('WK','4')); K=W*8
    with mp.get_context('spawn').Pool(W) as P: r=P.map(work,[(F[i::K],t+sec,lo) for i in range(K)],1)
    X=np.concatenate([z[0] for z in r]); Y=np.concatenate([z[1] for z in r]); np.savez(out,X=X,Y=Y); print(X.shape,'失敗',sum((z[2] for z in r),collections.Counter()),'局',len(set(Y[:,0])),'クラス',np.bincount(Y[:,2]),'%.0f秒'%(time.time()-t))
