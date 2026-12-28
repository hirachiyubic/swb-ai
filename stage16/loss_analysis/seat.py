import json,numpy as np,collections,math
G=json.load(open('games.json')); lb={r['agentId']:r for r in json.load(open('lb.json'))}
g=list(G.values()); y=np.array([x['winnerSeat']==0 for x in g]); a=np.array([x['firstAgentRating'] for x in g],float); b=np.array([x['secondAgentRating'] for x in g],float); day=np.array([x['finishedAt'][:10] for x in g])
wl=lambda m:f'{y[m].mean():.1%} ±{(y[m].mean()*(1-y[m].mean())/m.sum())**.5:.1%} ({m.sum()})'
print('先攻の勝率 全体',wl(np.ones(len(y),bool)))
for lo,hi in((0,1500),(1500,1600),(1600,1700),(1700,1800),(1800,3000)): print(' 両者',lo,hi,wl((a>=lo)&(a<hi)&(b>=lo)&(b<hi)))
for d in sorted(set(day)): print(d,wl(day==d),end=' ')
print()
# 今の登録が、直近(12/27以降)のデッキだとみなす。クラス別：後攻で持ったときの勝率（レート差を合わせた残差つき）
rec=day>='2026-12-27'; cl=lambda i:lb[i]['deckClass'] if i in lb else None
F=np.array([cl(x['firstAgentId']) or '-' for x in g]); S=np.array([cl(x['secondAgentId']) or '-' for x in g])
K=['エルフ','ロイヤル','ウィッチ','ドラゴン','ナイトメア','ビショップ','ネメシス']
# 席の差をレートで測る：logit(p)=h+c*(a-b)
def fit(m):
    X=np.c_[np.ones(m.sum()),(a[m]-b[m])/400*math.log(10)]; z=y[m].astype(float); t=np.zeros(2)
    for _ in range(25): p=1/(1+np.exp(-X@t)); H=X.T@(X*(p*(1-p))[:,None])+1e-6*np.eye(2); t+=np.linalg.solve(H,X.T@(z-p))
    s=np.sqrt(np.diag(np.linalg.inv(H))); return f'先攻の得 {t[0]*400/math.log(10):+.0f}±{s[0]*400/math.log(10):.0f}レート ({m.sum()})'
print('全体',fit(rec)); us=np.array([lb.get(x['firstAgentId'],{}).get('name','').startswith('swbai') or lb.get(x['secondAgentId'],{}).get('name','').startswith('swbai') for x in g])
for k in K: print(k,'先攻時',wl(rec&(F==k)&~us),'後攻時の勝率',f'{1-y[rec&(S==k)&~us].mean():.1%}',fit(rec&((F==k)|(S==k))&~us))
print('ネメシス先攻 対 ナイトメア後攻（うち以外）',wl(rec&~us&(F=='ネメシス')&(S=='ナイトメア')),'逆',wl(rec&~us&(S=='ネメシス')&(F=='ナイトメア')))
