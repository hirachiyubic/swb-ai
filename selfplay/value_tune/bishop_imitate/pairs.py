# 上位ビショップの1ターンの終わり方 E と、今のモデルの探索の終わり方 A を、同じ見えない札のもとで組にする
# pairs.py 出力 モデル 秒 設定,設定…  → x1[n,k+1,W,1792]（相手視点、低いほど良い）, x2（相手の応手の後、自分視点、高いほど良い）
import agree as G
from agree import *
LIB='/home/user/swb-ai/native/swb_ffi/target/release/libswb_ffi.so'; W=2
KEEP=[8,9,10,11,12,13,14,15,16,17,18,20,58,59]+[272+16*i+j for i in range(10) for j in (0,1,2,3,4)]+[272+16*i+10 for i in range(10)]+[432+8*i+j for i in range(10) for j in (0,1,2)]
BK=[8,9,12,13,14,15,16,17,18,21,22]+list(range(272,512))
def work(a):
    paths,model,cfgs,t1,seed0=a
    import search_duel as D, replay2data as R
    L=D.load_lib(LIB); L.swb_env_open.restype=C.c_void_p; L.swb_env_open.argtypes=[C.c_char_p]; L.swb_env_eval.restype=C.c_void_p; L.swb_env_eval.argtypes=[C.c_void_p]*3
    L.swb_teacher_world.restype=C.c_void_p; L.swb_teacher_world.argtypes=[C.c_void_p,C.c_void_p,C.c_uint64]
    M=D.Model('/home/user/models/'+model+'.onnx',1); sp=R.Spec(); X1=[];X2=[];Y=[]; st=collections.Counter()
    def ev(e):
        o=np.zeros(1792,np.uint8);mk=np.zeros(112,np.uint8);q=L.swb_env_eval(e,o.ctypes.data,mk.ctypes.data);A={z['action']:z['desc'] for z in json.loads(C.string_at(q).decode())};L.swb_free_string(q);return o,A
    L.swb_env_clone.restype=C.c_void_p; L.swb_env_clone.argtypes=[C.c_void_p]
    def replay(s0,ls,d,seat,dk,nm):
        # 実際の手を同じ局面の上でなぞる。同名の候補と対象選びは、実際の次の盤面に一番近いものを選ぶ
        g=L.swb_env_open(s0.encode())
        if not g: return None,'open'
        for l in ls[:-1]:
            want=R.key_of_log(l['description'],nm); _,A=ev(g); hit=[k for k,q in A.items() if R.key_of_desc(q)==want]
            nl=dict(l,seq=l['seq']+1); t=L.swb_env_open(sp.build(conv(R,d,nl,seat,dk)).encode())
            if not hit or not t: L.swb_env_free(g); (t and L.swb_env_free(t)); return None,'nohit'
            tg,_=ev(t); L.swb_env_free(t); fr=[]
            for h in hit[:4]:
                x=L.swb_env_clone(g); L.swb_env_step(x,h); fr.append(x)
            done=[]
            for _ in range(4):
                nx=[]
                for x in fr:
                    o,A=ev(x) if L.swb_env_status(x)<2 else (None,{})
                    ch=[k for k,q in A.items() if q.get('type')=='choose']
                    if ch:
                        for k in ch[:10]:
                            y=L.swb_env_clone(x); L.swb_env_step(y,k); nx.append(y)
                        L.swb_env_free(x)
                    elif o is None: L.swb_env_free(x)
                    else: done.append((int((o[KEEP]!=tg[KEEP]).sum()),len(done),x))
                fr=nx[:40]; [L.swb_env_free(y) for y in nx[40:]]
                if not fr: break
            [L.swb_env_free(x) for x in fr]; L.swb_env_free(g)
            if not done: return None,'dead'
            done.sort(key=lambda q:q[:2]); g=done[0][2]; [L.swb_env_free(q[2]) for q in done[1:]]
            if done[0][0]>3: L.swb_env_free(g); return None,'far'
        return g,None
    def leaves(e,b,rb,sd):
        r=[]
        for w in range(W):
            x=L.swb_teacher_world(b.t,e,sd*10+w)
            if not x: return None
            me=L.swb_env_status(x); _,A=ev(x); et=[k for k,d in A.items() if d.get('type')=='end_turn']
            if not et or L.swb_env_step(x,et[0]): L.swb_env_free(x); return None
            for _ in range(8):   # ターン終了時の自分の選択
                s=L.swb_env_status(x)
                if s!=me: break
                L.swb_env_step(x,b.act(x))
            if s>=2 or s==me: L.swb_env_free(x); return None
            o1,_=ev(x)
            for _ in range(60):
                s=L.swb_env_status(x)
                if s!=1-me: break
                a_=rb.act(x)
                if L.swb_env_step(x,a_): break
            o2=ev(x)[0] if s==me else np.zeros(1792,np.uint8)
            L.swb_env_free(x); r.append((o1,o2))
        return r
    for p in paths:
        if time.time()>t1: break
        d=json.loads(gzip.open(p,'rt').read()); m=d['_m']; ids=[m['firstAgentId'],m['secondAgentId']]
        if ids[0] not in lb or ids[1] not in lb: continue
        dk=[lb[i]['deckCardIds'] for i in ids]; seat=ids.index(m['_b']); oc=int(collections.Counter(str(x)[3] for x in dk[1-seat] if str(x)[3]!='0').most_common(1)[0][0])
        nm=R.H.name_map(d); T=collections.OrderedDict()
        for l in d['logs']:
            if l['seat']==seat and l['actionType'] in('move','end_turn'): T.setdefault(d['replayFrames'][l['seq']]['turnCount'],[]).append(l)
        for tn,ls in T.items():
            if time.time()>t1: break
            if len(ls)<2 or ls[-1]['actionType']!='end_turn': continue
            if any('エクストラPP' in z['description'] for z in ls): st['xp']+=1; continue
            es=[]
            try:
                s0=sp.build(conv(R,d,ls[0],seat,dk)); e0,why=replay(s0,ls,d,seat,dk,nm)
                if not e0: st[why]+=1; continue
                b=D.Bot(L,'1/6,reply_beam=1,reply_node_cap=30,reply_firsts=1,reply_per_first=1,reply_cap=1',1,None,0,oc,dk[1-seat]); rb=D.Bot(L,'1/6,reply_beam=1,reply_node_cap=30,reply_firsts=1,reply_per_first=1,reply_cap=1',2,None,0,6,dk[seat]); sd=int(d['gameId'][:6],16)*64+tn
                E=leaves(e0,b,rb,sd); L.swb_env_free(e0)
                if E is None: st['E']+=1; b.close(); rb.close(); continue
                N=[]
                for ci,c in enumerate(cfgs):
                    e=L.swb_env_open(s0.encode()); ab=D.Bot(L,c,seed0+ci+tn,M,.5,oc,dk[1-seat]); me=L.swb_env_status(e); ok=False
                    for _ in range(60):
                        if L.swb_env_status(e)!=me: break
                        _,A=ev(e); a_=ab.act(e)
                        if A[a_].get('type')=='end_turn': ok=True; break
                        if A[a_].get('type')=='use_extra_pp': break
                        L.swb_env_step(e,a_)
                    ab.close(); r=leaves(e,b,rb,sd) if ok else None; L.swb_env_free(e)
                    if r is None: st['A%d'%ci]+=1; break
                    N.append(r)
                b.close(); rb.close()
                if len(N)<len(cfgs): continue
                S=[E]+N; X1.append([[w[0] for w in s] for s in S]); X2.append([[w[1] for w in s] for s in S]); Y.append((int(d['gameId'][:7],16),tn,oc,m['winnerSeat']==seat)); st['ok']+=1
            except Exception as ex: st[repr(ex)[:60]]+=1
    sp.p.kill(); return np.array(X1,np.uint8),np.array(X2,np.uint8),np.array(Y,np.int64),st
if __name__=='__main__':
    out,model,sec,cf=sys.argv[1:5]; cf=cf.split('|'); used={o['g'] for o in json.load(open('dec.json'))}; sk=int(os.environ.get('SEED',1))
    fs=[f for f in sorted(glob.glob('g/*.gz')) if os.path.basename(f)[:-3] not in used]; random.Random(sk).shuffle(fs); t=time.time()
    with mp.get_context('spawn').Pool(4) as P: r=P.map(work,[(fs[i::4],model,cf,t+float(sec),sk*100) for i in range(4)],1)
    r=[z for z in r if len(z[0])]; np.savez_compressed(out,x1=np.concatenate([z[0] for z in r]),x2=np.concatenate([z[1] for z in r]),y=np.concatenate([z[2] for z in r])); print(sum((z[3] for z in r),collections.Counter()),'%.0f秒'%(time.time()-t))
    z=np.load(out); x=z['x1']; print(x.shape,'同じ終わり方','盤面',(x[:,1:][...,BK]==x[:,:1][...,BK]).all((2,3)).mean(0),'全部',(x[:,1:]==x[:,:1]).all((2,3)).mean(0))
