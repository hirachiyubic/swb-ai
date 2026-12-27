"""python duel.py OUT A B 担当 担当数 秒 [始まりの番号]   4局で席と先攻を入れ替える。続きから足せる"""
from h import *
out,ca,cb,me,k,lim=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]),float(sys.argv[6]); q0=int(sys.argv[7]) if len(sys.argv)>7 else 0
fn=f'{out}.{me}.jsonl'; i=len(open(fn).readlines()) if os.path.exists(fn) else 0; T0=time.time(); LOG=os.environ.get('LOG')
while time.time()-T0<lim:
    q,v=divmod(i,4); q=q0+q*k+me; i+=1; A,first=v&1,v>>1&1; foe=top[q*37%len(top)]; d=[nm,foe]
    e=game(d,900000+q,first); c=[ca,cb] if A==0 else [cb,ca]
    b=[mkbot(c[s],(q*4+v)*2+s+1,d[s],d[1-s],first==s) for s in (0,1)]; n=0; last=None; lg=[]
    while (st:=lib.swb_env_status(e)) in (0,1) and n<600:
        t=lib.swb_env_turn(e)
        if LOG and t!=last:
            last=t; w=view(e,1-st); lg.append([t,st,w['me'],w['opp']])
        a=b[st].act(e)
        if lib.swb_env_step(e,a)<0: raise RuntimeError(D.last_error(lib))
        n+=1
    w={2:0,3:1}.get(st); r=dict(q=q,v=v,A=A,first=int(first==A),win=None if w is None else int(w==A),foe=foe['class_name'],n=n,turn=lib.swb_env_turn(e),ta=round(sum(b[A].times),1),tb=round(sum(b[1-A].times),1))
    for x in b: x.close()
    lib.swb_env_free(e); open(fn,'a').write(json.dumps(r,ensure_ascii=False)+'\n')
    if LOG: open(fn+'.log','a').write(json.dumps([r,lg])+'\n')
