# ナイトメア340試合：手番ごとの場面、形勢（モデルの価値）、札の情報を1試合1行にする
import ctypes as C,json,glob,re,subprocess,sys,collections,numpy as np
from concurrent.futures import ThreadPoolExecutor
L=C.CDLL('/home/user/w/botroll/libswb_ffi.so'); P=C.c_void_p
L.swb_load_bundle.argtypes=[C.c_char_p]; L.swb_load_bundle(b'/home/user/w/botroll/data/swb_bundle.json')
L.swb_env_open.argtypes=[C.c_char_p];L.swb_env_open.restype=P;L.swb_env_free.argtypes=[P]
L.swb_env_eval.argtypes=[P,P,P];L.swb_env_eval.restype=P;L.swb_free_string.argtypes=[P]
F=C.CDLL('/home/user/w/botroll/libfasttoken.so');F.ft_load.restype=P;F.ft_load.argtypes=[C.c_char_p,C.c_int];F.ft_value.argtypes=[P,P,C.c_int,P]
net=F.ft_load(b'/home/user/w/fast/token_nm6.tkn',4)
cls=lambda d:collections.Counter(x//10000%10 for x in d if x//10000%10).most_common(1)[0][0]
J=[]
for R in('rv_nm6_roll100','rv_nm6_roll200','rv'):
    for n in('nm1','nm2'):
        if R=='rv' and n=='nm2': continue
        t=open(f'{R}/{n}/log',errors='replace').read()
        S={g:(tm,o,int(r)) for tm,g,o,r in re.findall(r'^(\S+) 対局開始 game=(\S+) seat=\d 相手=(.*)\((\d+)\)',t,re.M)}
        mull=dict(re.findall(r'対局開始 game=(\S+).*?Mulligan:(.*?)\n',t,re.S))
        for o,g in dict((g,(o,g)) for o,g in re.findall(r'\[1/1\] (\w+) vs .*?game=(\S+)',t)).values(): J.append((R,n,g,o,*S[g],mull.get(g,'')))
def spec(j):
    f=f'{j[0]}/{j[1]}/states/{j[2]}.jsonl'; S=[json.loads(l) for l in open(f)]
    q=subprocess.run(['dotnet','botroll/swbai.dll','specs','--states',f],capture_output=True,text=True).stdout.splitlines()
    return j,S,q
out=open('an/games.jsonl','w'); bad=0
with ThreadPoolExecutor(4) as ex:
    for j,S,q in ex.map(spec,J):
        A=[s for s in S if s['status']!='finished']
        if len(A)!=len(q): bad+=1; q=q+[None]*(len(A)-len(q))
        T=[]
        me='first' if S[0]['yourSeat']==0 else 'second'; op='second' if me=='first' else 'first'
        for s,sp in zip(A,q):
            if s['phase'].startswith('mull') or not sp: continue
            e=L.swb_env_open(sp.encode())
            if not e: continue
            o=np.zeros(1792,np.uint8); m=np.zeros(112,np.uint8); p=L.swb_env_eval(e,o.ctypes.data,m.ctypes.data); 
            if p: L.swb_free_string(p)
            v=np.zeros(1,np.float32); F.ft_value(net,o.ctypes.data,1,v.ctypes.data); L.swb_env_free(e)
            b=s['battle']; x=b[me]; y=b[op]; k=lambda z:[(c.get('cardId'),c.get('attack'),c.get('life')) for c in z['board'] if c]
            T.append(dict(seq=s['seq'],t=b['totalTurns'],v=round(float(v[0]),4),hp=x['life'],ohp=y['life'],pp=x['pp'],mpp=x['maxPp'],ep=x['ep'],sep=x['sep'],oep=y['ep'],osep=y['sep'],xe=x['extraPpEarlyUsed'],xl=x['extraPpLateUsed'],hand=x['handCount'],ohand=y['handCount'],bd=k(x),obd=k(y),hc=[c.get('cardId') for c in (s['battle'].get('hand') or x.get('hand') or x.get('publicHand') or [])]))
        E=S[-1]; b=E['battle']; d=[c['cardId'] for c in S[0]['battle'][op]['initialDeck']]
        out.write(json.dumps(dict(run=j[0],bot=j[1],g=j[2],win=j[3]=='win',time=j[4],opp=j[5],rate=j[6],mull=j[7],seat=S[0]['yourSeat'],cls=cls(d),deck=sorted(d),T=T,end=dict(t=b['totalTurns'],hp=b[me]['life'],ohp=b[op]['life'],fin=E['status'],deck=b[me]['deckCount']),hist=E['actionHistory']),ensure_ascii=False)+'\n')
print(len(J),'合わない',bad)
