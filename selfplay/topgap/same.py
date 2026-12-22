# 同じ局面の打ち比べ：上位ナイトメアの手番開始局面から、BOT2（モデル3・16/64・リーサル計算）が手番の終わりまで打ち、実際の上位の手番と要素別に比べる
import sys,os,json,types,gzip,collections,pickle,time,random,ctypes as C,multiprocessing as mp
sys.modules['swb_core']=types.SimpleNamespace(load_bundle=lambda *a:None)
sys.path[:0]=['/home/user/swb-ai/selfplay','/home/user/swb-ai/selfplay/replays','/home/user/w']
from leth import CL
lb={r['agentId']:r for r in json.load(open('/home/user/w/lb.json'))}; S=None
CFG='16/64,lethal_nodes=200000,lethal_worlds=4,lethal_ms=5000'; ONNX='/mnt/project-files/models/bot2_m3_m2_ladderfix2.onnx'
def summ(K):
    c=collections.Counter()
    for k in K:
        if k[0]=='attack': c['face' if k[2]=='leader' else 'trade']+=1
        elif k[0]=='play': c['play']+=1
        else: c[k[0]]+=1
    return dict(c)
def job(a):
    global S,L,D,RD,M
    f,seat,t=a
    if S is None:
        import search_duel as D, replay2data as RD
        L=D.load_lib(None); S=RD.Spec(); M=D.Model(ONNX,1)
        L.swb_env_open.restype=C.c_void_p; L.swb_env_open.argtypes=[C.c_char_p]
        L.swb_env_eval.restype=C.c_void_p; L.swb_env_eval.argtypes=[C.c_void_p]*3
    d=json.load(gzip.open(f,'rt')); m=d['_m']; ids=[m['firstAgentId'],m['secondAgentId']]
    if any(i not in lb for i in ids): return None
    dk=[lb[i]['deckCardIds'] for i in ids]; F=d['replayFrames']; me='first' if seat==0 else 'second'; nm=RD.H.name_map(d)
    ls=[l for l in d['logs'] if l['seat']==seat and l['actionType'] in('move','end_turn') and F[l['seq']][me]['turnCount']==t]
    if not ls or ls[-1]['actionType']!='end_turn': return None
    K=[RD.key_of_log(l['description'],nm) for l in ls]
    if None in K: return None
    cv=RD.convert_frame(d,ls[0]['seq'],seat,dk)
    for q in (0,1):
        P=cv['battle'][('first','second')[q]]
        for z in d['logs']:
            if z['seq']<ls[0]['seq'] and z['seat']==q and 'エクストラPP' in z['description']: P['extraPpEarlyUsed' if F[z['seq']][('first','second')[q]]['turnCount']<=5 else 'extraPpLateUsed']=True
    s=S.build(cv)
    if not s.startswith('{'): return None
    e=L.swb_env_open(s.encode())
    if not e: return None
    b=D.Bot(L,CFG,t*7+seat,M,0.5,CL[lb[ids[1-seat]]['deckClass']],dk[1-seat]); B=[]; xp=0; ok=True
    try:
        for _ in range(40):
            p=L.swb_env_eval(e,None,None); A={x['action']:x['desc'] for x in json.loads(C.string_at(p).decode())}; L.swb_free_string(p)
            x=b.act(e) if len(A)>1 else next(iter(A)); dd=A[x]; ty=dd.get('type')
            if ty=='use_extra_pp': xp=1
            k=RD.key_of_desc(dd)
            if k: B.append(k)
            if L.swb_env_step(e,x)!=0: ok=False; break
            if ty=='end_turn' or L.swb_env_status(e)>=2: break
    except Exception: ok=False
    b.close(); L.swb_env_free(e)
    if not ok: return None
    top=summ(K); bot=summ(B); top['xp']=int(any('エクストラPP' in l['description'] for l in ls)); bot['xp']=xp
    pl=lambda Z: collections.Counter(k[1] for k in Z if k[0]=='play')
    return dict(g=d['gameId'],seat=seat,t=t,top=top,bot=bot,ptop=dict(pl(K)),pbot=dict(pl(B)),same=pl(K)==pl(B),win=int(m['winnerSeat']==seat),canx=F[ls[0]['seq']][me]['canUseExtraPp'],lethal=int(B[-1][0]!='end_turn') if B else 0)
if __name__=='__main__':
    R=pickle.load(open('/home/user/w/feat.pkl','rb')); n=int(sys.argv[1]); random.seed(3); US=('swbai-nm-lethal','swbai-teacher-nm')
    J=[(f"/home/user/w/g/{r['id']}.gz",r['seat'],x['t']) for r in R if r['name'] not in US and r['R']>=1850 for x in r['turns'] if x['t']>=2]; random.shuffle(J); J=J[:n]; t0=time.time(); O=[]
    with mp.Pool(4) as P:
        for i,r in enumerate(P.imap_unordered(job,J)):
            if r: O.append(r)
            if i%40==39: pickle.dump(O,open('/home/user/w/same.pkl','wb')); print(i+1,len(O),'%.0f秒'%(time.time()-t0),flush=True)
    pickle.dump(O,open('/home/user/w/same.pkl','wb')); print('END',len(O))
