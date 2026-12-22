# リプレイ → 各ターン開始時の局面（手番側の視点の観測）と勝敗。探索の葉（ターンが渡った局面）と同じ種類の局面だけを使う
import json,gzip,glob,os,sys,collections,multiprocessing as mp
import numpy as np
sys.path.insert(0,'/home/user/swb-ai/selfplay/replays')
G=os.environ.get('G','/home/user/loop/games'); O=os.environ.get('O','/home/user/loop/data')
def work(paths):
    import urllib.request
    os.environ['DOTNET_gcServer']='0'
    import replay2data as R, swb_core as sc
    sp=R.Spec(); st=collections.Counter()
    for p in paths:
        try:
            d=json.load(gzip.open(p,'rt'))
            decks=DK.get(d['gameId'])
            obs=[];meta=[];seen=set()
            fr={f['seq']:k for k,f in enumerate(d['replayFrames'])}
            for l in d['logs']:
                if l['actionType'] not in ('move','end_turn'): continue
                k=l['seq']; f=d['replayFrames'][k]; key=(f['turnCount'],l['seat'])
                if key in seen: continue
                seen.add(key)
                try: g=sc.live_position(sp.build(R.convert_frame(d,k,l['seat'],decks)))
                except Exception as e: st['build_fail']+=1; continue
                obs.append(np.frombuffer(g.observation_v4(),np.uint8))
                w=d['_meta']['winnerSeat']
                me=f['first' if l['seat']==0 else 'second']; op=f['second' if l['seat']==0 else 'first']
                meta.append((l['seat'],1 if w==l['seat'] else -1,int(l['seat']==d['_us']),f['turnCount'],me['life'],op['life'],len(f['firstHand' if l['seat']==0 else 'secondHand']),len(me['board']),len(op['board'])))
                st['ok']+=1
            if obs: np.savez(f"{O}/{d['gameId']}.npz",obs=np.stack(obs),meta=np.array(meta,np.int16))
            st['games']+=1
        except Exception as e: st['skip']+=1; st[repr(e)[:80]]+=1
    sp.p.kill(); sp.p.wait(); return st
def decks_for(p):
    d=json.load(gzip.open(p,'rt')); return d['gameId'],(d['_meta']['firstAgentId'],d['_meta']['secondAgentId'])
if __name__=='__main__':
    os.makedirs(O,exist_ok=True)
    fs=[f for f in sorted(glob.glob(G+'/*.gz')) if not os.path.exists(O+'/'+os.path.basename(f)[:-8]+'.npz')]
    # デッキは対局の state（initialDeck）が正確だが遅いので、エージェントの登録デッキを使う（同じ相手は一度だけ問い合わせる）
    import urllib.request
    cp='/home/user/loop/agent_decks.json'; C=json.load(open(cp)) if os.path.exists(cp) else {}
    ids=dict(map(decks_for,fs)); need={a for t in ids.values() for a in t}-set(C)
    from concurrent.futures import ThreadPoolExecutor
    def q(a):
        for i in range(3):
            try: return a,json.load(urllib.request.urlopen(f'https://api.sv-ai-arena.dev/api/agents/{a}/games?pageSize=1',timeout=20))['agent']['deckCardIds']
            except Exception: pass
        return a,None
    with ThreadPoolExecutor(3) as ex: C.update({a:v for a,v in ex.map(q,need) if v})
    json.dump(C,open(cp,'w'))
    DK={g:[C.get(a),C.get(b)] for g,(a,b) in ids.items() if C.get(a) and C.get(b)}
    fs=[f for f in fs if os.path.basename(f)[:-8] in DK]
    print('games',len(fs),'decks',len(C),flush=True)
    tot=collections.Counter(); W=3
    with mp.Pool(W) as pool:
        for s in pool.imap_unordered(work,[fs[i:i+10] for i in range(0,len(fs),10)]): tot+=s
    print(dict(tot))
