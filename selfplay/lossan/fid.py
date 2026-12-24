# 遷移の忠実度: 局面kに実際の手を打った結果と、局面k+1の観測を比べる
import sys,os,json,gzip,glob,types,random,collections,itertools,ctypes as C,multiprocessing as mp,time
sys.modules['swb_core']=types.SimpleNamespace(load_bundle=lambda *a:None)

sys.path[:0]=['/home/user/swb-ai/selfplay/replays','/home/user/swb-ai/selfplay']
import numpy as np
# collect.py の出力フォルダを COL に渡すと、その meta.json と decks.json を使う。LIB と SWB_BUNDLE で、第11弾を足したエンジンに替えられる
COL=os.environ.get('COL'); ROOT='/home/user/swb-ai/'; LIB=os.environ.get('LIB',ROOT+'native/bin/linux-x64/libswb_ffi.so')
if COL:
    lb={i:{'deckCardIds':d} for i,d in json.load(open(COL+'/decks.json')).items()}; META={g['gameId']:dict(g,_b=g['topAgentId']) for g in json.load(open(COL+'/meta.json'))}
else: lb={r['agentId']:r for r in json.load(open('/home/user/n/lb.json'))}
KEEP=[8,9,10,11,12,13,14,15,16,17,18,20,58,59]+[272+16*i+j for i in range(10) for j in (0,1,2,3,4,5,6,9)]+[272+16*i+10 for i in range(10)]+list(range(432,512))
def work(paths):
    import replay2data as R, search_duel as D
    L=D.load_lib(LIB); L.swb_env_open.restype=C.c_void_p; L.swb_env_open.argtypes=[C.c_char_p]; L.swb_env_eval.restype=C.c_void_p; L.swb_env_eval.argtypes=[C.c_void_p]*3
    sp=R.Spec(); out=[]; err=collections.Counter()
    def ev(e):
        o=np.zeros(D.OBS,np.uint8);mk=np.zeros(112,np.uint8);q=L.swb_env_eval(e,o.ctypes.data,mk.ctypes.data);A=json.loads(C.string_at(q).decode());L.swb_free_string(q);return o,A
    for p in paths:
        d=json.loads(gzip.open(p,'rt').read()); m=d['_m'] if '_m' in d else META[d['gameId']]; ids=[m['firstAgentId'],m['secondAgentId']]
        if ids[0] not in lb or ids[1] not in lb: continue
        dk=[lb[i]['deckCardIds'] for i in ids]; nm=R.H.name_map(d); seat=ids.index(m['_b'])
        fr={f['seq']:i for i,f in enumerate(d['replayFrames'])}
        for l in d['logs']:
            if l['seat']!=seat or l['actionType']!='move': continue
            want=R.key_of_log(l['description'],nm)
            if want is None or None in want or 'エクストラPP' in l['description']: continue
            try:
                s0=sp.build(R.convert_frame(d,l['seq'],seat,dk)); s1=sp.build(R.convert_frame(d,l['seq']+1,seat,dk))
                e1=L.swb_env_open(s1.encode())
                if not e1 or not s0.startswith('{'): err['spec']+=1; continue
                o1,_=ev(e1); L.swb_env_free(e1); best=None
                def rec(seq,depth):
                    nonlocal best
                    e=L.swb_env_open(s0.encode())
                    if not e: return
                    for a in seq: L.swb_env_step(e,a)
                    o,A=ev(e); L.swb_env_free(e)
                    ch=[a['action'] for a in A if a['desc'].get('type')=='choose']
                    if ch and depth<3:
                        for a in ch[:10]: rec(seq+[a],depth+1)
                    else:
                        k=np.array([z for z in KEEP if o[z]!=o1[z]],int); bv=[(int(z),int(o[z]),int(o1[z])) for z in k]
                        if best is None or len(bv)<len(best): best=bv
                e=L.swb_env_open(s0.encode())
                if not e: err['open']+=1; continue
                _,A=ev(e); L.swb_env_free(e)
                hit=[a['action'] for a in A if R.key_of_desc(a['desc'])==want]
                if not hit: out.append((want[0],l['description'].split('（')[0],-1,[],os.path.basename(p),l['seq'])); continue
                for h in hit[:4]: rec([h],0)
                out.append((want[0],l['description'].split('（')[0],len(best),best,os.path.basename(p),l['seq']))
            except Exception as ex: err[repr(ex)[:80]]+=1
    sp.p.kill(); return out,err
if __name__=='__main__':
    fs=sorted(glob.glob(sys.argv[2])); random.Random(5).shuffle(fs); fs=fs[:int(sys.argv[1])]
    with mp.get_context('spawn').Pool(4) as P: r=P.map(work,[fs[i::4] for i in range(4)],1)
    O=[x for a in r for x in a[0]]; print(sum((a[1] for a in r),collections.Counter()),len(O)); json.dump(O,open(sys.argv[3],'w'),ensure_ascii=False)
