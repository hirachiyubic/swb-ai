"""方策の教師作り。python gen.py OUT 担当 秒 重み   方策どうしの対局の途中で、打てる手すべてを同じ世界の先打ちで採点して保存する"""
from leak import *
out,me,lim,kd=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),sys.argv[4]; W=int(os.environ.get('W','32')); DEP=int(os.environ.get('DEP','2'))
os.makedirs(out,exist_ok=True); net=model(kd); T0=time.time(); g=me+16*int(os.environ.get('G0','0')); part=len([f for f in os.listdir(out) if f.startswith(f'{me}_')]); g+=16*100000*part
fo=json.load(open(X+'v4z/focus_nightmare.json'))['opponents']; buf=[]; np.random.seed(g%2**31)
def save():
    global part,buf
    if not buf: return
    k=len(buf); q=np.full((k,112),np.nan,np.float32)
    for i,b in enumerate(buf): q[i,b[2]]=b[3]
    np.savez_compressed(f'{out}/{me}_{part}.npz',obs=np.stack([b[0] for b in buf]),mask=np.stack([b[1] for b in buf]),q=q,g=np.array([b[4] for b in buf]),nm=np.array([b[5] for b in buf]),v=np.array([b[6] for b in buf],np.float32)); part+=1; buf=[]
while time.time()-T0<lim:
    rng=random.Random(g); foe=rng.choice(top) if rng.random()<.5 else rng.choices(fo,[o['seen'] for o in fo])[0]; first=rng.random()<.5; d=[nm,foe]; e=game(d,7000000+g,int(first))
    B=[PBot(f'pol:{kd}',g*2+s+1,d[s],d[1-s],int(first)==s) for s in (0,1)]; n=0; tried=set(); tt=-1
    while (p:=lib.swb_env_status(e)) in (0,1) and n<500:
        n+=1
        if lib.swb_env_turn(e)==0: lib.swb_env_step(e,B[p].act(e)); continue
        o,m=obs(e); v,lg=net.policy(o,m); lg=lg[0]; acts=[a for a in range(112) if m[0,a] and lg[a]>-1e8]
        t=lib.swb_env_turn(e); h=hash(o.tobytes())
        if t!=tt: tt=t; tried=set()
        a=next((a for a in sorted(acts,key=lambda a:-lg[a]) if (h,a) not in tried),acts[0])
        if len(acts)>1 and rng.random()<.12: buf.append((o[0],m[0],acts,roll(B[p],e,acts,g*1000+n,W,DEP),g,p==0,v[0]))
        if len(acts)>1 and rng.random()<.2: z=np.exp(lg[acts]-lg.max()); a=int(np.random.choice(acts,p=z/z.sum()))
        tried.add((h,a)); lib.swb_env_step(e,a)
    for x in B: x.close()
    lib.swb_env_free(e); g+=16
    if len(buf)>=500: save()
    if os.environ.get("V"): print(g,n,len(buf),round(time.time()-T0,1),flush=True)
save()
