# 実戦の1ターン目から打ち直し、相手役（ネメシス）の融合・起動などの回数を数える： style.py 秒   実戦の回数は棋譜の「融合」「アクト」の行から数えた
import sys,os,json,gzip,glob,collections,random,ctypes as C,multiprocessing as mp,time
os.environ.setdefault('LIB','/tmp/v4.so'); sys.path.insert(0,'/home/user/swb-ai/selfplay/lossan'); import branch as B,pilot as P,numpy as np
def kind(a):
    q=a['desc']; t=q['type']
    if t=='choose':
        if q.get('choice_kind')!='fusion': return 'choose'
        o=q['option']['option_id']; return 'f_ok' if o=='fusion:confirm' else 'f_cancel' if o=='fusion:cancel' else 'f_mat'
    return t
def job(j):
    f,who,search,seed=j
    if B.S is None: B.init(); B.L.swb_env_eval.argtypes=[C.c_void_p]*3; B.L.swb_env_eval.restype=C.c_void_p
    d=json.load(gzip.open(f,'rt')); x=B.spec(d,1,1)
    if not x: return None
    dk=x[1]; root=B.L.swb_env_open(x[0].encode()); W=[B.D.Bot(B.L,B.CFG,seed*2+i+1,P.model('m3' if i==0 else who),.5,B.cls(dk[1-i]),dk[1-i]) for i in (0,1)]
    env=B.L.swb_env_sample(W[0].t,root,seed); RG=np.random.default_rng(seed); c=collections.Counter(); pend=0; ex=None; T=collections.defaultdict(collections.Counter); can=0
    while (s:=B.L.swb_env_status(env))<2:
        if s==1 or not search:
            o=(C.c_uint8*1792)(); p=B.L.swb_env_eval(env,o,None); acts=json.loads(C.string_at(p).decode()); B.L.swb_free_string(p)
        if search: a=W[s].act(env)
        else:
            l=P.model('m3' if s==0 else who).sess.run(['logits'],{'obs':np.frombuffer(o,np.uint8).astype(np.float32)[None]})[0][0]; I=[z['action'] for z in acts]; e=np.exp(l[I]-l[I].max()); a=int(RG.choice(I,p=e/e.sum()))
        if s==1:
            q=next(z for z in acts if z['action']==a); k=kind(q); c[k]+=1; pend=pend+1 if k=='f_mat' else pend; c['fused_mats']+=pend if k=='f_ok' else 0; pend=0 if k!='f_mat' else pend; T[min(12,(B.L.swb_env_turn(env)+1)//2)][k]+=1; ks={kind(z) for z in acts}
        B.L.swb_env_step(env,a)
    c['turns']=(B.L.swb_env_turn(env)+1)//2; return who,search,s==3 or s==1,dict(c),{t:(v['f_ok'],v['end_turn']) for t,v in T.items()},int(s==2)
if __name__=='__main__':
    AD=json.load(open('/home/user/loop/agent_decks.json')); F=[]
    for f in sorted(glob.glob('/home/user/loop/g5/*.gz')):
        d=json.load(gzip.open(f,'rt'))
        if d['_us']==1 and AD.get(d['_meta']['firstAgentId']) and B.cls(AD[d['_meta']['firstAgentId']])==7: F.append(f)
    J=[(f,w,0,i+k*100) for w in('ppo_fc_allclass_v1','m3','top_b') for k in range(3) for i,f in enumerate(F)]+[(f,'ppo_fc_allclass_v1',1,i) for i,f in enumerate(F)]
    R=collections.defaultdict(list); t0=time.time()
    with mp.get_context('spawn').Pool(int(os.environ.get('WK','4'))) as Q:
        for r in Q.imap(job,J):
            if r: R[r[:2]].append(r)
            if time.time()-t0>float(sys.argv[1]): Q.terminate(); break
    for k,v in R.items():
        c=collections.Counter(); T=collections.defaultdict(lambda:[0,0])
        for r in v:
            c.update(r[3])
            for t,(a,b) in r[4].items(): T[t][0]+=a; T[t][1]+=b
        print(k,len(v),'BOT2の勝ち%.2f'%(sum(r[5] for r in v)/len(v)),{a:round(b/len(v),2) for a,b in c.items()},{t:round(a/b,2) for t,(a,b) in sorted(T.items()) if b},flush=True)
