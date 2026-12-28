# 方策だけの対局で、倒し切れる手順（リーサル）があったのに倒さなかった手番を数える。番の初めと途中の全局面で、リーサル計算だけを回す
import ctypes as C,json,glob,re,subprocess,sys,collections
L=C.CDLL('/home/user/w/botpol/libswb_ffi.so'); P=C.c_void_p
L.swb_load_bundle.argtypes=[C.c_char_p]; print(L.swb_load_bundle(b'/home/user/w/botpol/data/swb_bundle.json'))
L.swb_env_open.argtypes=[C.c_char_p];L.swb_env_open.restype=P;L.swb_env_free.argtypes=[P]
L.swb_teacher_new.argtypes=[C.c_int,C.c_int,C.c_uint64];L.swb_teacher_new.restype=P;L.swb_teacher_free.argtypes=[P]
L.swb_teacher_set_param.argtypes=[P,C.c_char_p,C.c_float];L.swb_teacher_act.argtypes=[P,P]
L.swb_teacher_set_pool.argtypes=[P,C.c_long,C.POINTER(C.c_long),C.c_int];L.swb_teacher_lethal_stats.argtypes=[P,C.POINTER(C.c_uint64),C.c_int]
cls=lambda d:collections.Counter(x//10000%10 for x in d if x//10000%10).most_common(1)[0][0]
T=G=0; miss=collections.defaultdict(list); tot=collections.Counter()
for n in('nm1','nm2'):
    res=dict((g,o) for o,g in re.findall(r'^\S+ \[1/1\] (\w+) vs .*?game=(\S+)',open(f'rv/{n}/log').read(),re.M))
    for g,o in res.items():
        f=f'rv/{n}/states/{g}.jsonl'; S=[json.loads(l) for l in open(f)]; S=[s for s in S if s['status']!='finished']
        specs=subprocess.run(['dotnet','botpol/swbai.dll','specs','--states',f],capture_output=True,text=True).stdout.splitlines()
        if len(specs)!=len(S): print('数が合わない',g,len(specs),len(S)); continue
        turns={}
        for s,sp in zip(S,specs):
            if s['phase'].startswith('mull'): continue
            t=s['battle']['totalTurns']; op=s['battle']['second' if s['yourSeat']==0 else 'first']
            if t in turns: continue
            e=L.swb_env_open(sp.encode())
            if not e: continue
            h=L.swb_teacher_new(1,1,1); d=[c['cardId'] for c in op['initialDeck']]; L.swb_teacher_set_pool(h,cls(d),(C.c_long*len(d))(*d),len(d))
            for k,v in((b'lethal_nodes',300000),(b'lethal_worlds',8),(b'lethal_ms',4000),(b'node_cap',50)): L.swb_teacher_set_param(h,k,v)
            L.swb_teacher_act(h,e); a=(C.c_uint64*6)(); L.swb_teacher_lethal_stats(h,a,6)
            if a[1]>0: turns[t]=1
            L.swb_teacher_free(h); L.swb_env_free(e)
        last=max(s['battle']['totalTurns'] for s in S); tot[o]+=1
        m=[t for t in turns if not(o=='win' and t==last)]
        if m: miss[o].append((n,g[:8],m,last))
print(tot,{k:len(v) for k,v in miss.items()}); print(dict(miss))
