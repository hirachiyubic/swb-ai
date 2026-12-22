# qd.py n out cfg|model|alpha ... : 検証用の局面で、手ごとの評価値と方策を保存
import sys; sys.path.insert(0,'/tmp/lad/tools')
from ag import *
import ag,numpy as np
BC=os.environ.get('BC','bc_f3,bc_a3,bc_p3,bc_f').split(',')
def j2(a):
    import search_duel as D,onnxruntime as ort
    c,i=a
    if ag.O is None:
        ag.O=json.load(open(os.environ['DEC'])); ag.L=D.load_lib('/tmp/lad/lib_prior.so'); L=ag.L
        L.swb_env_open.restype=C.c_void_p; L.swb_env_open.argtypes=[C.c_char_p]; L.swb_env_eval.restype=C.c_void_p; L.swb_env_eval.argtypes=[C.c_void_p]*3; L.swb_teacher_last_q.argtypes=[C.c_void_p]*3+[C.c_int]
        so=ort.SessionOptions(); so.intra_op_num_threads=1; ag.S=[ort.InferenceSession(f'/tmp/lad/{b}.onnx',so) for b in BC]
    L=ag.L; cfg,m,al=c.split('|'); o=ag.O[i]; e=L.swb_env_open(o['spec'].encode())
    if not e: return c,i,None
    x=np.zeros(1792,np.uint8); mk=np.zeros(112,np.uint8); p=L.swb_env_eval(e,x.ctypes.data,mk.ctypes.data); A={x_['action']:x_['desc'] for x_ in json.loads(C.string_at(p).decode())}; L.swb_free_string(p)
    if len(A)<=1: L.swb_env_free(e); return c,i,None
    if m not in ML: ML[m]=D.Model(NM.get(m,m),1)
    t=time.time(); b=D.Bot(L,cfg,i+1,ML[m],float(al),o['oc'],o['od']); a_=b.act(e); qa=np.zeros(112,np.int32); qv=np.zeros(112,np.float32); n=L.swb_teacher_last_q(b.t,qa.ctypes.data,qv.ctypes.data,112); b.close(); L.swb_env_free(e); dt=time.time()-t
    pr=[]
    for s in ag.S:
        l=s.run(['logits'],{'obs':x[None].astype(np.float32)})[0][0]; l=np.where(mk>0,l,-1e9); l=l-l.max(); l=l-np.log(np.exp(l).sum()); pr.append({int(k):float(l[k]) for k in A})
    K=[tuple(z) for z in o['keys']]; ks={}
    for k,d in A.items():
        q=key(d) or (d.get('type','?'),); ks[k]=(int(o['xp']),int(o['x0'])) if q[0]=='use_extra_pp' else (int(q in K),int(q==K[0]))
    return c,i,dict(a=a_,q={int(qa[z]):float(qv[z]) for z in range(n)},pr=pr,ks=ks,t=dt,end=[k for k,d in A.items() if d.get('type')=='end_turn'])
if __name__=='__main__':
    n=min(int(sys.argv[1]),len(json.load(open(os.environ['DEC'])))); V=sys.argv[3:]; R=collections.defaultdict(dict); t=time.time()
    with mp.get_context('spawn').Pool(4) as P:
        for c,i,r in P.imap_unordered(j2,[(v,i) for i in range(n) for v in V],4):
            if r: R[c][i]=r
    json.dump(R,open(sys.argv[2],'w')); print({c:len(x) for c,x in R.items()},time.time()-t)
