# 自分の対局（新マリガン後）を、クラス・先後・相手レートで集計し、負けの形を出す： hist.py ログ…
import re,json,gzip,sys,collections,os
C=json.load(open('/home/user/loop/agent_decks.json')); CL=dict(zip('1234567','エルフ ロイヤル ウィッチ ドラゴン ナイトメア ビショップ ネメシス'.split()))
A=collections.defaultdict(lambda:[0,0]); L=[]
for k in sys.argv[1:]:
    for g in re.findall(r'\] (?:win|loss|draw).*?game=([0-9a-f-]{36})',open(f'/home/user/runs/{k}.log').read()):
        p=f'/home/user/loop/games/{g}.json.gz'
        if not os.path.exists(p): continue
        d=json.load(gzip.open(p,'rt')); u=d['_us']; o=d['_meta']['secondAgentId' if u==0 else 'firstAgentId']; r=d['secondAgentRating' if u==0 else 'firstAgentRating'] or 0; w=d['_meta']['winnerSeat']==u
        c=CL.get(collections.Counter(str(x)[3] for x in (C.get(o) or [100070]) if str(x)[3]!='0').most_common(1)[0][0]) if C.get(o) else '?'
        for key in ('全部',c,'先攻' if u==0 else '後攻','相手1750〜' if r>=1750 else '相手1650〜' if r>=1650 else '相手1550〜' if r>=1550 else '相手〜1550'): A[key][not w]+=1
        f=d['replayFrames'][-1]; me=f['first' if u==0 else 'second']; op=f['second' if u==0 else 'first']; L.append((k,'勝' if w else '負',c,r,'先' if u==0 else '後','T%d'%me['turnCount'],'体力%d-%d'%(me['life'],op['life']),'残EP%d/%d'%(me['ep'],me['sep']),'手札%d'%me['handCount']))
for k,(a,b) in sorted(A.items()): print(k,f'{a}-{b}')
for x in L[-int(os.environ.get('N','0')):] if os.environ.get('N') else []: print(*x)
