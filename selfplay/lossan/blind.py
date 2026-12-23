# 盤面の受け渡しの不具合（証拠の重なりと融合の素材が消える）が、BOT2 の勝率をどれだけ下げるかを測る
#   blind.py 秒 種 出力.json 自分の席 相手のクラス番号
# 実戦の1ターン目から打ち直す。BOT2 は毎手、自分から見える情報だけの局面を作り直して考える（ランクマと同じ）。
# old は不具合つきの受け渡し、new は直したもの。相手役は BOT2 と同じモデルで、局面をそのまま見る。同じ局面・同じ種で比べる
import sys,os,json,gzip,random,time,ctypes as C,multiprocessing as mp
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import branch as B
CLUE=(90001210,11003210)
def breaks(v):
    for z in('me','opp'):
        p=v[z]
        for b in p.get('board',[]):
            if b.get('kind')=='amulet': b.pop('clue_count',None)
        fs=p.pop('fusions',[]); p.pop('spent_materials',None)
        if z=='opp' and fs:  # 融合したので持っていると分かるはずの札も、ただの伏せ札に見えていた
            sl={f['slot'] for f in fs if f['zone']=='hand'}; kh=[k for k in p.get('known_hand',[]) if k['slot'] not in sl]
            p['hand_hidden']=p.get('hand_hidden',0)+len(p['hand'])-len(kh); p['hand']=[k['card'] for k in kh]; p['known_hand']=kh; p.pop('known_runtime',None)
    return v
def job(j):
    f,us,how,seed=j
    if B.S is None:
        B.init(); B.L.swb_env_view.argtypes=[C.c_void_p,C.c_int64,C.c_uint64]; B.L.swb_env_view.restype=C.c_void_p; B.L.swb_env_eval.argtypes=[C.c_void_p]*3; B.L.swb_env_eval.restype=C.c_void_p
    L=B.L; err=lambda: B.D.last_error(L)
    try:
        d=json.load(gzip.open(f,'rt')); x=B.spec(d,us,1)
        if not x: return None
        root=L.swb_env_open(x[0].encode()); dk=x[1]; T=[B.D.Bot(L,B.CFG,seed*2+i+1,B.M,.5,B.cls(dk[1-i]),dk[1-i]) for i in (0,1)]; env=L.swb_env_sample(T[0].t,root,seed); L.swb_env_free(root)
        if not env: raise RuntimeError(err())
        fail=0; F=set()
        while (s:=L.swb_env_status(env))<2:
            e=None
            if s==0:
                z=L.swb_env_eval(env,None,None); A=json.loads(C.string_at(z).decode()); L.swb_free_string(z); ok={a['action'] for a in A}
                # 効果の選択の途中では作り直せないので、そのときだけ元の局面で選ぶ
                if not any(a['desc'].get('type')=='choose' for a in A) and (q:=L.swb_env_view(env,0,seed)):
                    v=json.loads(C.string_at(q).decode()); L.swb_free_string(q); [v[z].pop('hand_links',None) for z in('me','opp')]  # 実戦の受け渡しにもない情報
                    e=L.swb_env_open(json.dumps(breaks(v) if how=='old' else v).encode())
                    if not e: fail+=1; F.add(err())
            a=T[s].act(e or env)
            if e and a not in ok: fail+=1; a=T[s].act(env)
            if e: L.swb_env_free(e)
            if L.swb_env_step(env,a): raise RuntimeError(err())
        L.swb_env_free(env); [t.close() for t in T]
        return how,d['gameId'],(.5 if s==4 else int(s==2)),fail,sorted(F)
    except Exception as e: return 'ERR',how+repr(e)[:200],0,0
if __name__=='__main__':
    sec,sd,out,us,c=float(sys.argv[1]),int(sys.argv[2]),sys.argv[3],int(sys.argv[4]),int(sys.argv[5]); AD=json.load(open('/home/user/loop/agent_decks.json')); P=[]
    for n in sorted(os.listdir(B.G)):
        d=json.load(gzip.open(B.G+'/'+n,'rt')); m=d['_meta']; o=AD.get(m['secondAgentId' if us==0 else 'firstAgentId'])
        if d['_us']==us and o and B.cls(o)==c: P.append(B.G+'/'+n)
    random.Random(sd).shuffle(P); print('対局',len(P),flush=True); J=[(f,us,w,sd*1000+k*100+i) for k in range(20) for i,f in enumerate(P) for w in('old','new')]; t0=time.time(); R=[]
    with mp.get_context('spawn').Pool(int(os.environ.get('WK','4'))) as Q:
        for x in Q.imap(job,J):
            R.append(x)
            if len(R)%8==0: json.dump(R,open(out,'w'))
            if time.time()-t0>sec: Q.terminate(); break
    json.dump(R,open(out,'w'))
