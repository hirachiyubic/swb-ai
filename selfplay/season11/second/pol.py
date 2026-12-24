import sys,json,time,random,numpy as np,onnxruntime as ort,swb_core as sc
sc.load_bundle('/home/user/swb-ai/data/swb_bundle.json'); D=json.load(open('/home/user/s11/meta.json')); KEEP=open('/home/user/s11/keep.txt').read().strip().split(',')
def sess(p):
    o=ort.SessionOptions(); o.intra_op_num_threads=1; return ort.InferenceSession(p,o,providers=['CPUExecutionProvider'])
def pick(S,gs,T=0,rng=None):
    X=np.stack([np.frombuffer(g.observation_v4(),np.uint8) for g in gs]).astype(np.float32); L=S.run(['logits'],{'obs':X})[0]; out=[]
    for l,g in zip(L,gs):
        a=g.legal_actions(); q=l[a]
        if T: q=q/T+rng.gumbel(size=len(a))
        out.append(a[int(np.argmax(q))])
    return out
if __name__=='__main__':
    m,mine,n=sys.argv[1],sys.argv[2],int(sys.argv[3]); S=sess(m); T=sc.Teacher(1,4,1); W=[0,0]; t0=time.time(); st=0
    G=[]
    for i in range(n):
        f=KEEP[i//2%14]; a,b=D[mine],D[f]; G.append((sc.new_game(sorted(a['cards']),a['class_id'],sorted(b['cards']),b['class_id'],500+i//2,i%2),i%2))
    live=list(range(n)); cnt=[0]*n
    while live:
        mv=[i for i in live if G[i][0].decision_player==0]
        if mv:
            for i,a in zip(mv,pick(S,[G[i][0] for i in mv])): G[i][0].step(a); cnt[i]+=1; st+=1
        for i in live:
            g=G[i][0]
            while not g.terminated and not g.truncated and g.decision_player==1: g.step(T.act(g))
        live=[i for i in live if not G[i][0].terminated and not G[i][0].truncated and cnt[i]<400]
    print(m.split('/')[-1],mine,'vs Teacher1/4',[sum(g.winner==0 for g,f in G if f==s) for s in (0,1)],n,'%.0f秒 %d手'%(time.time()-t0,st),flush=True)
