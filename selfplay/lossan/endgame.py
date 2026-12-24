# 相手（ネメシスなど）が実戦で勝った対局を、勝つ何ターンか前から、相手の本当の手札で両席とも AI に打ち直させる。
#   endgame.py 秒 出力.json 自分(BOT2)の席 相手のクラス番号 相手役 何ターン前（0=勝った手番）…
import sys,os,json,gzip,time,random,multiprocessing as mp
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import branch as B, pilot as P
def job(j):
    f,us,who,k,seed=j
    try:
        if B.S is None: B.init()
        d=json.load(gzip.open(f,'rt')); o=1-us; F=d['replayFrames']; me=('first','second')[o]
        T=max(F[l['seq']][me]['turnCount'] for l in d['logs'] if l['seat']==o and l['actionType'] in('move','end_turn'))
        if T-k<1: return None
        x=B.spec(d,o,T-k)
        if not x: return 'ERR','spec',k,0
        dk=x[1]; root=B.L.swb_env_open(x[0].encode())
        W=[B.D.Bot(B.L,B.CFG,seed*2+i+1,P.model(who if i==0 else 'm3'),.5,B.cls(dk[1-i]),dk[1-i]) for i in (0,1)]
        env=B.L.swb_env_sample(W[0].t,root,seed); B.L.swb_env_free(root)
        if not env: raise RuntimeError(B.D.last_error(B.L))
        t0=B.L.swb_env_turn(env); t1=t0
        while (s:=B.L.swb_env_status(env))<2:
            t1=B.L.swb_env_turn(env)
            if B.L.swb_env_step(env,W[s].act(env)): raise RuntimeError(B.D.last_error(B.L))
        B.L.swb_env_free(env); [w.close() for w in W]
        return d['gameId'],int(s==2),k,(t1-t0)//2
    except Exception as e: return 'ERR',repr(e)[:200],k,0
if __name__=='__main__':
    sec,out,us,c,who,K=float(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5],[int(k) for k in sys.argv[6:]]
    AD=json.load(open('/home/user/loop/agent_decks.json')); G=[]
    for n in sorted(os.listdir(B.G)):
        if not n.endswith('.gz'): continue
        d=json.load(gzip.open(B.G+'/'+n,'rt')); m=d['_meta']; o=AD.get(m['secondAgentId' if us==0 else 'firstAgentId'])
        if d['_us']==us and o and B.cls(o)==c and m['winnerSeat']==1-us: G.append(B.G+'/'+n)
    print('相手が勝った対局',len(G),flush=True); J=[(f,us,who,k,100+i) for k in K for i,f in enumerate(G)]; R=[]; t0=time.time()
    with mp.get_context('spawn').Pool(int(os.environ.get('WK','4'))) as Q:
        for x in Q.imap_unordered(job,J):
            if x: R.append(x)
            if time.time()-t0>sec: Q.terminate(); break
    json.dump(R,open(out,'w'))
    for k in K:
        x=[r for r in R if r[2]==k and r[0]!='ERR']; e=[r for r in R if r[2]==k and r[0]=='ERR']
        if x: print(f'{k}ターン前から: {len(x)}局 相手の勝ち {sum(r[1] for r in x)/len(x):.0%}、その手番で勝ち {sum(r[1] and r[3]==0 for r in x)/len(x):.0%}',flush=True)
        if e: print('  失敗',len(e),e[0][1],flush=True)
