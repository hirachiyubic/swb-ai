# 自分の手番の開始局面で「伏せ札によらず確実なリーサル」があるかを同じ計算で調べ、実際にその手番で勝ったかを見る
import sys,os,json,types,gzip,glob,collections,pickle,time,ctypes as C,multiprocessing as mp,random
sys.modules['swb_core']=types.SimpleNamespace(load_bundle=lambda *a:None)
sys.path[:0]=['/home/user/swb-ai/selfplay','/home/user/swb-ai/selfplay/replays']
lb={r['agentId']:r for r in json.load(open('/home/user/w/lb.json'))}
S=None
def job(a):
    global S,L,D,RD
    f,seat=a
    if S is None:
        import search_duel as D, replay2data as RD
        L=D.load_lib(None); S=RD.Spec()
        L.swb_env_open.restype=C.c_void_p; L.swb_env_open.argtypes=[C.c_char_p]
        L.swb_teacher_lethal_stats.argtypes=[C.c_void_p,C.POINTER(C.c_uint64),C.c_int]
    d=json.load(gzip.open(f,'rt')); m=d['_m']; ids=[m['firstAgentId'],m['secondAgentId']]
    if any(i not in lb for i in ids): return []
    dk=[lb[i]['deckCardIds'] for i in ids]; me,op=('first','second') if seat==0 else ('second','first'); out=[]; seen=set()
    F=d['replayFrames']; lastt=max([F[l['seq']][me]['turnCount'] for l in d['logs'] if l['seat']==seat] or [0])
    for l in d['logs']:
        if l['seat']!=seat or l['actionType'] not in('move','end_turn'): continue
        fr=F[l['seq']]; t=fr[me]['turnCount']
        if t in seen: continue
        seen.add(t)
        if fr[op]['life']>14 or t<5: continue
        won=int(t==lastt and m['winnerSeat']==seat and d['logs'][-1]['seat']==seat)
        try: spec=S.build(RD.convert_frame(d,l['seq'],seat,dk)); e=L.swb_env_open(spec.encode())
        except Exception: e=None
        if not e: out.append((d['gameId'],seat,t,fr[op]['life'],won,None)); continue
        b=D.Bot(L,'1/1,lethal_nodes=200000,lethal_worlds=4,lethal_ms=4000',1,None,0.0,CL[lb[ids[1-seat]]['deckClass']],dk[1-seat]); b.act(e)
        q=(C.c_uint64*8)(); L.swb_teacher_lethal_stats(b.t,q,8); b.close(); L.swb_env_free(e)
        out.append((d['gameId'],seat,t,fr[op]['life'],won,int(q[1]>0)))
    return out
CL={'エルフ':1,'ロイヤル':2,'ウィッチ':3,'ドラゴン':4,'ナイトメア':5,'ビショップ':6,'ネメシス':7}
if __name__=='__main__':
    R=pickle.load(open('/home/user/w/feat.pkl','rb')); n=int(sys.argv[1]); US=('swbai-nm-lethal','swbai-teacher-nm'); random.seed(1)
    A=[r for r in R if r['name']=='swbai-nm-lethal' and r['t']>='2026-12-22T14']; B=[r for r in R if r['name'] not in US and r['R']>=1850]
    random.shuffle(A); random.shuffle(B); t0=time.time()
    for nm,X in (('自分',A[:n]),('上位',B[:n])):
        with mp.Pool(4) as P: Y=[y for z in P.imap_unordered(job,[(f"/home/user/w/g/{r['id']}.gz",r['seat']) for r in X]) for y in z]
        ok=[y for y in Y if y[5] is not None]; h=[y for y in ok if y[5]]
        print(nm,'局',len(X),'手番',len(Y),'再現不可',len(Y)-len(ok),'確実なリーサルあり',len(h),'その手番で勝った',sum(y[4] for y in h),'見逃し',len(h)-sum(y[4] for y in h),'| リーサルなし判定で勝った',sum(y[4] for y in ok if not y[5]),'%.0f秒'%(time.time()-t0),flush=True)
        pickle.dump(Y,open(f'/home/user/w/leth_{"us" if nm=="自分" else "top"}.pkl','wb'))
