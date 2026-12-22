# ランクマと同じ形：候補はいつもナイトメアを持ち、相手デッキは元のモデルが打つ。同じ種・同じデッキで候補どうしを比べる
import sys,json,random,time,os,collections,multiprocessing as mp
import mduel as D
if __name__=='__main__':
    B='/home/user/models/ppo_focus_u88114.onnx'; cfg=sys.argv[1]; sec=float(sys.argv[2]); sd0=int(sys.argv[3]); ms=sys.argv[4:]
    C=json.load(open('/home/user/loopb/agent_decks.json')); r=random.Random(sd0); K=sorted(k for k in C if len(C[k])==40); J=[]; oc=os.environ.get('OPP'); cl_=lambda d:collections.Counter(str(x)[3] for x in d if str(x)[3]!='0').most_common(1)[0][0]
    if oc: K=[k for k in K if cl_(C[k])==oc]
    print('相手デッキ',len(K))
    for p in range(2000):
        d=C[r.choice(K)]; cid=int(collections.Counter(str(x)[3] for x in d if str(x)[3]!='0').most_common(1)[0][0])
        J+=[(m,B,cfg,sd0*10000+p,d,cid,p&1) for m in ms]
    t=time.time(); R=[]
    with mp.get_context('spawn').Pool(3) as P:
        for x in P.imap(D.job,J):
            R.append(x[0] or 0)
            if time.time()-t>sec: P.terminate(); break
    n=len(R)//len(ms); json.dump([ms,R[:n*len(ms)]],open(f'/home/user/loopb/nms_{sd0}.json','w'))
    print(cfg,n,'局ずつ',{os.path.basename(m):f'{sum(R[i:n*len(ms):len(ms)])}/{n}' for i,m in enumerate(ms)})
