# 方策だけ（探索なし）で速く打ち、マリガンだけを変えて比べる。同じ種・相手デッキ。残し方が違う手札だけ打つ
import sys,json,random,time,ctypes as C,numpy as np,os,collections
sys.path[:0]=['/home/user/swb-ai/selfplay','/home/user/w']
import search_duel as sd, mm, md, onnxruntime as ort
def main(sec,s0,out):
    L=sd.load_lib(None); L.swb_env_eval.restype=C.c_void_p; L.swb_env_eval.argtypes=[C.c_void_p]*3
    so=ort.SessionOptions(); so.intra_op_num_threads=1; S=ort.InferenceSession('/mnt/project-files/models/ppo_fcplus_focus_u88114.onnx',so,providers=['CPUExecutionProvider']); 
    on=[o.name for o in S.get_outputs()]; inn=[(i.name,i.shape) for i in S.get_inputs()]; print(inn,on)
    W=np.load('mull_w.npy'); lb=[r for r in json.load(open('lb.json')) if r['rating']>=1700 and len(r['deckCardIds'])==40]; CL={n:i+1 for i,n in enumerate(mm.CLN)}
    r=random.Random(s0); obs=np.zeros((512,sd.OBS),np.uint8); mask=np.zeros((512,112),np.uint8); A=[]; k=0; R=collections.defaultdict(dict); mine=sd.expand(sd.NIGHTMARE); t0=time.time(); pol=[0,0,0]; hands={}
    def ev(e,i): 
        p=L.swb_env_eval(e,obs[i].ctypes.data,mask[i].ctypes.data); return p
    def spawn():
        nonlocal k
        while True:
            o=r.choice(lb); cid=CL[o['deckClass']]; seed=s0*1000000+k; k+=1; first=seed&1; P=[]
            for v in (0,1):
                e=L.swb_game_new(sd.ids(mine),5,sd.ids(o['deckCardIds']),cid,seed,first); P.append(e)
            G=[]
            for v,e in enumerate(P):
                while L.swb_env_status(e)==1:   # 相手が先攻なら相手のマリガンは先に済ませる（方策）
                    p=ev(e,0); L.swb_free_string(p); q=S.run(['logits' if 'logits' in on else on[0]],{'obs':obs[:1].astype(np.float32)})[0][0]; q=np.where(mask[0]>0,q,-1e9); L.swb_env_step(e,int(q.argmax()))
                p=ev(e,0); AA=json.loads(C.string_at(p).decode()); L.swb_free_string(p); H=md.hand(AA); t=mm.table_keep(H,cid-1); u=mm.keep(W,H,first and 1 or 0,cid-1)
                if v==0:
                    q=S.run(['logits' if 'logits' in on else on[0]],{'obs':obs[:1].astype(np.float32)})[0][0]; q=np.where(mask[0]>0,q,-1e9); a=int(q.argmax())-45; pp=[int(not a>>i&1) for i in range(4)]; pol[0]+=1; pol[1]+=pp==t; pol[2]+=pp==u
                kk=t if v==0 else u; G.append((e,45+sum(1<<i for i,x in enumerate(kk) if not x)))
            if t==u: [L.swb_env_free(e) for e in P]; R['same']['n']=R['same'].get('n',0)+1; continue
            for v,(e,a) in enumerate(G): L.swb_env_step(e,a); A.append((e,seed,v))
            hands[seed]=(H,t,u,seed&1,cid); return
    done=0
    while time.time()-t0<sec:
        while len(A)<256: spawn()
        for i,(e,sdd,v) in enumerate(A): L.swb_free_string(ev(e,i))
        n=len(A); q=S.run(['logits' if 'logits' in on else on[0]],{'obs':obs[:n].astype(np.float32)})[0]; q=np.where(mask[:n]>0,q,-1e9).argmax(1); B=[]
        for (e,sdd,v),a in zip(A,q):
            if L.swb_env_step(e,int(a)): raise RuntimeError(sd.last_error(L))
            st=L.swb_env_status(e)
            if st>=2: R[sdd][v]=.5 if st==4 else int(st==2); L.swb_env_free(e); done+=1
            else: B.append((e,sdd,v))
        A=B
    json.dump(dict(pol=pol,same=R['same'],pairs=[(R[s][0],R[s][1],*hands[s]) for s in R if s!='same' and len(R[s])==2]),open(out,'w')); print('局',done,'%.0f秒'%(time.time()-t0))
if __name__=='__main__': main(float(sys.argv[1]),int(sys.argv[2]),f'fast_{sys.argv[2]}.json')
