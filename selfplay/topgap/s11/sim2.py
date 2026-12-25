# 方策だけの対局で、マリガンだけを変えて比べる。同じ種・同じ相手デッキ。 sim2.py 秒 種 腕,腕 出力.json / sim2.py sum 出力.json...
# 環境変数 FIRST=1 で先攻だけ、ONLY=ビショップ で相手クラスを絞る
import sys,json,random,time,ctypes as C,numpy as np,os,collections,re
os.environ.setdefault('SWB_FFI','/home/user/bot11m/libswb_ffi.so'); sys.path[:0]=['/home/user/swb-ai/selfplay']
import search_duel as sd, onnxruntime as ort
src=open('/home/user/swb-ai/csharp/src/SwbAi.Core/Decks.cs').read(); i=src.find('Nightmare11Revive ='); DECK={int(a):int(b) for a,b in re.findall(r'\[(\d+)\] = (\d)',src[i:i+700].split('};')[0])}
TB={int(a):{int(x):int(y) for x,y in re.findall(r'\[(\d{8})\] = (\d)',b)} for a,b in re.findall(r'\[(\d)\] = new Dictionary<int, int> \{(.*?)\}',src[src.index(' NightmareMulliganByClass = new'):].split('\n    };')[0])}
CLN=['エルフ','ロイヤル','ウィッチ','ドラゴン','ナイトメア','ビショップ','ネメシス']; CL={n:i+1 for i,n in enumerate(CLN)}
BUN='/home/user/bot11m/data/swb_bundle.json'; N2I={x['name']:x['card_id'] for x in json.load(open(BUN))['cards'] if x['card_id'] in DECK}
def tkeep(t,H):
    k=collections.Counter(); o=[]
    for c in H: ok=k[c]<t.get(c,0); k[c]+=ok; o.append(int(ok))
    return o
def hand(A):
    b=min(x['action'] for x in A); d={x['action']-b:x['desc']['option']['label'] for x in A}
    return [N2I[d[1<<i].split('：')[1]] for i in range(4)]
def main(sec,s0,arms,out,keepers,only=None,n0=192):
    L=sd.load_lib(None); L.swb_env_eval.restype=C.c_void_p; L.swb_env_eval.argtypes=[C.c_void_p]*3
    so=ort.SessionOptions(); so.intra_op_num_threads=1; S=ort.InferenceSession('/home/user/models/run50b_30M_20261225.onnx',so,providers=['CPUExecutionProvider'])
    lb=[r for r in json.load(open('lb.json')) if r['rating']>=1550 and len(r['deckCardIds'])==40 and r['deckClass'] in (os.environ['ONLY'].split(',') if os.environ.get('ONLY') else CL) and 'swbai' not in r['name']]
    r=random.Random(s0); obs=np.zeros((512,sd.OBS),np.uint8); mask=np.zeros((512,112),np.uint8); A=[]; k=0; R=collections.defaultdict(dict); hands={}; mine=sd.expand(DECK); t0=time.time(); done=0
    ev=lambda e,i:L.swb_env_eval(e,obs[i].ctypes.data,mask[i].ctypes.data)
    def pi(n): q=S.run(['logits'],{'obs':obs[:n].astype(np.float32)})[0]; return np.where(mask[:n]>0,q,-1e9)
    def spawn():
        nonlocal k
        o=r.choice(lb); cid=CL[o['deckClass']]; seed=s0*1000000+(2*k if os.environ.get('FIRST') else k); k+=1; first=seed&1; G=[]; ks=[]
        for ar in arms:
            e=L.swb_game_new(sd.ids(mine),5,sd.ids(o['deckCardIds']),cid,seed,first)
            if not e: raise RuntimeError(sd.last_error(L))
            while L.swb_env_status(e)==1: L.swb_free_string(ev(e,0)); L.swb_env_step(e,int(pi(1)[0].argmax()))
            p=ev(e,0); H=hand(json.loads(C.string_at(p).decode())); L.swb_free_string(p)
            if ar=='P': a=int(pi(1)[0].argmax()); kk=[int(not (a-45)>>i&1) for i in range(4)]
            else: kk=[int(x) for x in keepers[ar](H,int(first!=0),cid)]
            G.append(e); ks.append(kk)
        hands[seed]=(H,first,cid,ks); uniq={}
        for v,(e,kk) in enumerate(zip(G,ks)):
            if tuple(kk) in uniq: L.swb_env_free(e); continue
            uniq[tuple(kk)]=v
        if len(uniq)==1 and len(arms)>1:
            L.swb_env_free(G[0]); return   # 全部同じ残し方なら打たない
        for kk,v in uniq.items(): L.swb_env_step(G[v],45+sum(1<<i for i,x in enumerate(kk) if not x)); A.append((G[v],seed,kk))
    while time.time()-t0<sec or False:
        while len(A)<n0: spawn()
        for i,(e,_,_) in enumerate(A): L.swb_free_string(ev(e,i))
        q=pi(len(A)).argmax(1); B=[]
        for (e,sdd,kk),a in zip(A,q):
            if L.swb_env_step(e,int(a)): raise RuntimeError(sd.last_error(L))
            st=L.swb_env_status(e)
            if st>=2: R[sdd][kk]=.5 if st==4 else int(st==2); L.swb_env_free(e); done+=1
            else: B.append((e,sdd,kk))
        A=B
    rows=[(s,hands[s],{str(list(k)):v for k,v in R[s].items()}) for s in hands]
    json.dump(dict(arms=arms,rows=rows),open(out,'w')); print('局',done,'手札',len(hands),'%.0f秒'%(time.time()-t0),flush=True)
def summ(files):
    import itertools
    D=[]; 
    for f in files: d=json.load(open(f)); arms=d['arms']; D+=d['rows']
    X=collections.defaultdict(list); tot=0
    for s,(H,first,cid,ks),res in D:
        u={str(k) for k in ks}
        if len(u)>1 and len(res)<len(u): continue   # 途中
        tot+=1
        for i,j in itertools.combinations(range(len(arms)),2):
            v=0 if ks[i]==ks[j] else res[str(ks[j])]-res[str(ks[i])]; X[(i,j,'全')].append(v); X[(i,j,'先' if first==0 else '後')].append(v); X[(i,j,CLN[cid-1])].append(v)
    print('手札',tot); 
    for (i,j,g),v in sorted(X.items(),key=lambda t:(t[0][:2],t[0][2])): v=np.array(v); print(arms[j],'-',arms[i],g,len(v),'%+.1f%% ±%.1f'%(100*v.mean(),100*v.std()/len(v)**.5),'違う手札%.0f%%'%(100*(v!=0).mean()))
if __name__=='__main__':
    if sys.argv[1]=='sum': summ(sys.argv[2:]); raise SystemExit
    import keepers; main(float(sys.argv[1]),int(sys.argv[2]),sys.argv[3].split(','),sys.argv[4],keepers.K)
