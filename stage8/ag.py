# ag.py n 'cfg|model|alpha' ... ：上位の判断との一致率
import sys,os,json,types,collections,time,ctypes as C,multiprocessing as mp
sys.modules['swb_core']=types.SimpleNamespace(load_bundle=lambda *a:None)
sys.path[:0]=['/tmp/lad/tools','/home/user/swb-ai/selfplay']
MD='/mnt/project-files/models/'; NM={'f':MD+'ppo_fcplus_focus_u88114.onnx','a':MD+'ppo_fc_allclass_v1.onnx','p':MD+'ppo_fcplus_u77352.onnx','e':'/tmp/lad/ens3.onnx','b3':MD+'bot2_loop3.onnx','b5':MD+'bot2_loop5.onnx','b1':MD+'bot2_loop1.onnx','b4':MD+'bot2_loop4.onnx','b2':MD+'bot2_loop2.onnx'}
O=None;ML={};L=None
def key(d):
    t=d.get('type')
    if t=='end_turn': return ('end_turn',)
    if t=='attack':
        g=d['target']; return ('attack',d.get('attacker'),'leader' if g.get('zone')=='leader' else g.get('card'))
    if t in('evolve','super_evolve','activate','begin_fusion'): return (t,d.get('card'))
    if t in('play','play_special'): return ('play',d.get('card'))
def job(a):
    global O,L
    import search_duel as D
    c,i=a
    if O is None:
        O=json.load(open(os.environ.get('DEC','/tmp/lad/dec.json'))); L=D.load_lib(os.environ.get('LIB','/tmp/lad/lib_hold.so'))
        L.swb_env_open.restype=C.c_void_p; L.swb_env_open.argtypes=[C.c_char_p]; L.swb_env_eval.restype=C.c_void_p; L.swb_env_eval.argtypes=[C.c_void_p]*3
    cfg,m,al=c.split('|'); o=O[i]; e=L.swb_env_open(o['spec'].encode())
    if not e: return c,i,None
    p=L.swb_env_eval(e,None,None); A={x['action']:x['desc'] for x in json.loads(C.string_at(p).decode())}; L.swb_free_string(p)
    if len(A)<=1: L.swb_env_free(e); return c,i,None
    if m!='none' and m not in ML: ML[m]=D.Model(NM.get(m,m),1)
    t=time.time(); b=D.Bot(L,cfg,i+1,ML.get(m),float(al),o['oc'],o['od']); x=b.act(e); b.close(); L.swb_env_free(e)
    k=key(A[x]) or (A[x].get('type','?'),); K=[tuple(z) for z in o['keys']]
    LAST[0]=k
    if k[0]=='use_extra_pp': return c,i,(int(o['xp']),int(o['x0']),k[0],K[0][0],time.time()-t)
    return c,i,(int(k in K),int(k==K[0]),k[0],K[0][0],time.time()-t)
def jobk(a):
    global KEEP
    r=job(a)
    return a[1],(LAST[0] if r[2] else None)
LAST=[None]
if __name__=='__main__':
    n=int(sys.argv[1]); V=sys.argv[2:]; J=[(v,i) for i in range(n) for v in V]; R=collections.defaultdict(dict); t=time.time()
    with mp.get_context('spawn').Pool(int(os.environ.get('W','3'))) as P:
        for c,i,r in P.imap_unordered(job,J,4):
            if r: R[c][i]=r
    I=set.intersection(*[set(R[v]) for v in V]); print('局面',len(I),'%.0f秒'%(time.time()-t)); b=V[0]
    for v in V:
        h=[R[v][i][0] for i in I]; f=[R[v][i][1] for i in I]; up=sum(R[v][i][0]>R[b][i][0] for i in I); dn=sum(R[v][i][0]<R[b][i][0] for i in I)
        early=sum(R[v][i][2]=='end_turn' and R[v][i][3]!='end_turn' for i in I); late=sum(R[v][i][2]!='end_turn' and R[v][i][3]=='end_turn' for i in I)
        print('%-60s 手番内一致 %.1f%% 次の手一致 %.1f%% 対基準 +%d -%d 早く終了 %d 続けすぎ %d %.2f秒/手'%(v,100*sum(h)/len(h),100*sum(f)/len(f),up,dn,early,late,sum(R[v][i][4] for i in I)/len(I)))
    json.dump({v:{str(i):R[v][i] for i in I} for v in V},open('/tmp/lad/ag_last.json','w'))
