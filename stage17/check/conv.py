# 上位のキマイラウィッチの手番だけを学習データにする： python conv.py 番号 台数
import sys,os,json,gzip,glob,time
os.environ['SWB_BUNDLE']='/home/user/v4/bundle.json'
sys.path.insert(0,'/home/user/rk/selfplay/replays')
import numpy as np, replay2data as R, swb_core as sc, collections
i,n=int(sys.argv[1]),int(sys.argv[2]); os.makedirs('d',exist_ok=True)
sp=R.Spec(); T=collections.Counter()
while True:
    fs=[f for f in sorted(glob.glob('g9/*.gz')) if int(os.path.basename(f)[:6],16)%n==i and not os.path.exists('d/'+os.path.basename(f)[:-3]+'.npz')]
    if not fs:
        if True: break
        time.sleep(5); continue
    for p in fs:
        d=json.load(gzip.open(p,'rt')); m=d['_meta']; o,h,mk,w,t,sd=[],[],[],[],[],[]
        if m['decks']:
            nm=R.H.name_map(d); T['games']+=1
            for l in d['logs']:
                if l['actionType'] not in('move','end_turn') or not m['exp'][l['seat']]: continue
                want=R.key_of_log(l['description'],nm)
                try: g=sc.live_position(sp.build(R.convert_frame(d,l['seq'],l['seat'],m['decks'])))
                except Exception as e: T['build_fail']+=1; T[repr(e)[:80]]+=1; continue
                a=g.legal_actions(); hit=[x for x in a if R.key_of_desc(json.loads(sc.describe_action(g,x)))==want]
                if not hit: T['nomatch']+=1; T['nomatch '+str(want[0] if want else l['description'][:20])]+=1; continue
                T['ok']+=1; b=np.zeros(112,np.uint8); b[a]=1; q=np.zeros(112,np.uint8); q[hit]=1
                o.append(np.frombuffer(g.observation_v4(),np.uint8)); mk.append(b); h.append(q); w.append(1 if m['winnerSeat']==l['seat'] else -1); t.append(l['seq']); sd.append(l['seat'])
        f='d/'+os.path.basename(p)[:-3]
        np.savez_compressed(f+'.tmp.npz',obs=np.array(o,np.uint8).reshape(-1,1792),mask=np.array(mk,np.uint8).reshape(-1,112),hit=np.array(h,np.uint8).reshape(-1,112),win=np.array(w,np.int8),seq=np.array(t),seat=np.array(sd)); os.replace(f+'.tmp.npz',f+'.npz')
        if T['games']%20==0: print(dict(T),flush=True)
print('END',dict(T))
