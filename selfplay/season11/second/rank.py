# 上位の後攻の1ターンを再現し、同じ出発点からのいまのBot（ens2 2/8）と軽い探索の打ち方を並べる： rank.py クラス 下限レート 席 局数 出力
import json,gzip,os,sys,collections,random,re,time,pickle,multiprocessing as mp,ctypes as C,numpy as np
os.environ.setdefault('SWB_FFI','/home/user/swb-ai/native/bin/linux-x64/libswb_ffi.so'); os.environ['RAYON_NUM_THREADS']='1'
sys.path[:0]=['/home/user/swb-ai/selfplay','/home/user/swb-ai/selfplay/replays']
MODEL='/home/user/models/ens2.onnx'; S=None; SEATN=('first','second')
lb=json.load(open('/home/user/sec/raw/lb.json')); DK={**json.load(open('/home/user/loop/agent_decks.json')),**{a['agentId']:a['deckCardIds'] for a in lb}}
def key(desc,m):
    s=re.sub(r'（.*?）$','',desc); mm=re.match(r'(.+)を(エンハンス|アクセラレート|結晶|アミュレット)(で|として)プレイ$',s)
    return ('play',m.get(R.strip(mm[1]))) if mm else R.key_of_log(desc,m)
def init():
    global S,sc,R,D,L,M,T
    import swb_core as sc, replay2data as R, search_duel as D
    L=D.load_lib(None); M=D.Model(MODEL,1); S=R.Spec(); T=[sc.Teacher(1,4,1),sc.Teacher(1,2,2)]
    L.swb_env_open.restype=C.c_void_p; L.swb_env_open.argtypes=[C.c_char_p]
def bsum(P): return collections.Counter((c['cardId'],c['attack'] or 0,c['defense'] or 0) for c in P['board'])
def dist(g,f,seat):
    # live_position は手番側を 0 番に置くので、席に読み替える
    v=sc.summary(g)['players']; d=0
    for s in (0,1):
        P=f[SEATN[seat if s==0 else 1-seat]]; q=v[s]; d+=min(abs(q['hp']-P['life']),4); a=collections.Counter((c['card'],c.get('atk',0) or 0,c.get('hp',0) or 0) for c in q['board']); b=bsum(P); d+=sum(((a-b)+(b-a)).values())
    return d
def J(g,a): return json.loads(sc.describe_action(g,a))
def feat(g0,g,acts):
    a,b=sc.summary(g0)['players'],sc.summary(g)['players']; return acts
def obs(g): return np.frombuffer(g.observation_v4(),np.uint8)
def human(g0,d,ls,m,seat,st):
    g=g0.clone_game(); K=[]; X=0
    for l in ls:
        want=key(l['description'],m); f=d['replayFrames'][l['seq']+1]
        if 'エクストラPP' in l['description']:
            x=[a for a in g.legal_actions() if J(g,a)['type']=='use_extra_pp']
            if not x: st['noxpp']+=1; return None
            g.step(x[0]); X=1
        acts=g.legal_actions(); hit=[a for a in acts if R.key_of_desc(J(g,a))==want]
        if not hit: st['nomatch']+=1; return None
        fr=[]
        for a in hit[:4]: h=g.clone_game(); h.step(a); fr.append(h)
        if l['actionType']!='end_turn':
            for _ in range(5):
                nx=[]
                for h in fr:
                    if h.terminated or h.decision_player!=0: nx.append(h); continue
                    la=h.legal_actions()
                    if la and all(J(h,a).get('type')=='choose' for a in la):
                        for a in la[:10]: k=h.clone_game(); k.step(a); nx.append(k)
                    else: nx.append(h)
                fr=nx[:40]
            bd,i=min((dist(h,f,seat),i) for i,h in enumerate(fr)); g=fr[i]
            if bd>6: st['far']+=1; return None
        else: g=fr[0]
        K.append(want)
        if g.terminated: st['won']+=1; return None
    return (g,K,X) if g.decision_player!=0 else None
def bot(g0,spec,seat,ocl,odk,t):
    g=g0.clone_game(); e=L.swb_env_open(spec.encode()); b=D.Bot(L,'2/8',t*7+seat,M,.5,ocl,odk); K=[]; X=0
    try:
        for _ in range(50):
            a=b.act(e); dd=J(g,a); X|=dd['type']=='use_extra_pp'; k=R.key_of_desc(dd)
            if k: K.append(k)
            g.step(a)
            if L.swb_env_step(e,a) or g.terminated: return None
            if g.decision_player!=0: return g,K,int(X)
    except Exception: return None
    finally: b.close(); L.swb_env_free(e)
def quick(g0,seat,rng,nr,tch):
    g=g0.clone_game(); n=0
    while not g.terminated and g.decision_player==0 and n<60:
        a=rng.choice(g.legal_actions()) if nr>0 else tch.act(g); nr-=1; g.step(a); n+=1
    return None if g.terminated or g.decision_player==0 else g
def pl(g,seat):
    v=sc.summary(g)['players']; q=lambda p: (p['hp'],len(p['board']),sum(c.get('atk',0) or 0 for c in p['board']),sum(c.get('hp',0) or 0 for c in p['board'])); return q(v[seat])+q(v[1-seat])
def work(a):
    if S is None: init()
    f,ids,cls,rt,win,_,gid,seat,only=a; st=collections.Counter(); out=[]
    d=json.load(gzip.open(f,'rt')); m=R.H.name_map(d); F=d['replayFrames']; dk=[DK[i] for i in ids]; me=SEATN[seat]
    turns=collections.OrderedDict()
    for l in d['logs']:
        if l['seat']==seat and l['actionType'] in ('move','end_turn'): turns.setdefault(F[l['seq']][me]['turnCount'],[]).append(l)
    rng=random.Random(gid)
    for t,ls in turns.items():
        if ls[-1]['actionType']!='end_turn' : st['skip']+=1; continue
        try:
            cv=R.convert_frame(d,ls[0]['seq'],seat,dk)
            for z in d['logs']:
                if z['seq']<ls[0]['seq'] and 'エクストラPP' in z['description']:
                    q=SEATN[z['seat']]; cv['battle'][q]['extraPpEarlyUsed' if F[z['seq']][q]['turnCount']<=5 else 'extraPpLateUsed']=True
            spec=S.build(cv); g0=sc.live_position(spec)
        except Exception: st['build']+=1; continue
        try: h=human(g0,d,ls,m,seat,st)
        except Exception as e: st['H '+repr(e)[:50]]+=1; continue
        if h is None: continue
        b=bot(g0,spec,seat,cls[1-seat],dk[1-seat],t)
        if b is None: st['botwin']+=1; continue
        N=[quick(g0,seat,rng,*x) for x in ((0,T[0]),(0,T[1]),(1,T[1]),(2,T[1]),(4,T[1]))]
        N=[x for x in N if x]; 
        if len(N)<3: continue
        N=(N+N)[:5]; st['ok']+=1
        out.append(dict(x=np.stack([obs(h[0]),obs(b[0])]+[obs(x) for x in N]),s0=obs(g0),g=gid,t=t,win=int(win==seat),R=rt[seat],Ro=rt[1-seat],oc=cls[1-seat],ko=h[1],kb=b[1],xh=h[2],xb=b[2],pp=F[ls[0]['seq']][me]['maxPp'],canx=F[ls[0]['seq']][me]['canUseExtraPp'],a0=pl(g0,0),ah=pl(h[0],0),ab=pl(b[0],0)))
    return out,st
if __name__=='__main__':
    c,lo,seat,n,o=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]; wk=int(sys.argv[6]) if len(sys.argv)>6 else 4
    Q=[r for r in json.load(open('idx.json')) if r[2][seat]==c and all(r[2]) and (r[3][seat] or 0)>=lo and r[4] in (0,1)]; random.Random(1).shuffle(Q); Q=Q[:n]
    O=[]; st=collections.Counter(); t0=time.time()
    with mp.Pool(wk) as P:
        for i,(a,s) in enumerate(P.imap_unordered(work,[r+[seat,0] for r in Q])):
            O+=a; st+=s
            if i%50==49 or i+1==len(Q): pickle.dump(O,open(o,'wb')); print(i+1,len(O),dict(st),'%.0f秒'%(time.time()-t0),flush=True)
