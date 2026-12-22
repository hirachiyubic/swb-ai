import pickle,collections,math,statistics as S
R=pickle.load(open('/home/user/w/feat.pkl','rb'))
US={'swbai-nm-lethal','swbai-teacher-nm'}
A=[r for r in R if r['name'] in US and r['t']>='2026-12-22T14']; B=[r for r in R if r['name'] not in US and r['R']>=1850]; Ch=[r for r in R if r['name']=='Nightmare-Champ']
E=lambda r:1/(1+10**((r['Ro']-r['R'])/400))
mean=lambda v:sum(v)/len(v) if v else float('nan')
def z(a,b):
    if len(a)<5 or len(b)<5: return 0
    return (mean(a)-mean(b))/math.sqrt(S.pvariance(a)/len(a)+S.pvariance(b)/len(b)+1e-9)
G=[('自分',A),('上位',B),('1位',Ch)]
print('件数',[(n,len(x)) for n,x in G],collections.Counter(r['name'] for r in B))
for s in (0,1):
    print('先攻' if s==0 else '後攻',[(n,sum(r['seat']==s for r in x),'勝率%.2f 相手R%.0f 相手基準換算R%.0f'%(mean([r['win'] for r in x if r['seat']==s]),mean([r['Ro'] for r in x if r['seat']==s]),mean([r['Ro'] for r in x if r['seat']==s])+400*math.log10(max(.01,mean([r['win'] for r in x if r['seat']==s]))/max(.01,1-mean([r['win'] for r in x if r['seat']==s]))))) for n,x in G])
fol=lambda bd:[c for c in bd if c[3]=='follower']
def tb(r,f): return {x['t']:f(x) for x in r['turns']}
FE={'残りPP':lambda x:x['pp'],'出せる札があるのに残したPP':lambda x:x['pp'] if x['minc']<=x['pp'] else 0,'自体力':lambda x:x['life'],'相手体力':lambda x:x['olife'],'手札':lambda x:x['hand'],'相手手札':lambda x:x['ohand'],
 '自盤面攻撃':lambda x:sum(c[0] for c in fol(x['bd'])),'自盤面数':lambda x:len(fol(x['bd'])),'守護数':lambda x:sum('守護' in c[2] for c in x['bd']),'相手盤面攻撃(返す直前)':lambda x:sum(c[0] for c in fol(x['obd'])),'相手盤面数':lambda x:len(fol(x['obd'])),'EP残':lambda x:x['ep'],'SEP残':lambda x:x['sep'],
 '次の相手ターンの被ダメ':lambda x:x['life']-x['nl'] if 'nl' in x else None,'次の相手ターンで失う体数':lambda x:len(fol(x['bd']))-x['nb'] if 'nb' in x else None}
for s in (0,1):
    print('=====','先攻' if s==0 else '後攻')
    for k,f in FE.items():
        L=[]
        for t in range(1,11):
            v=[[y for r in x if r['seat']==s for q in r['turns'] if q['t']==t for y in [f(q)] if y is not None] for _,x in G]
            L.append('T%d %.1f/%.1f/%.1f(z%+.1f)'%(t,mean(v[0]),mean(v[1]),mean(v[2]),z(v[0],v[1])))
        print(k,' '.join(L))
    print('エクストラPP初回',[(n,{t:round(c/sum(r['seat']==s for r in x),2) for t,c in sorted(collections.Counter(r['xpp'][0][0] if r['xpp'] else 99 for r in x if r['seat']==s).items())}) for n,x in G]) if s else 0
    for ty in 'ES': print('進化' if ty=='E' else '超進化','初回平均T,回数',[(n,'%.2f'%mean([min(e[0] for e in r['evo'] if e[1]==ty) for r in x if r['seat']==s and any(e[1]==ty for e in r['evo'])]),'%.2f'%mean([sum(e[1]==ty for e in r['evo']) for r in x if r['seat']==s])) for n,x in G])
    print('終局ターン',[(n,'勝%.1f 負%.1f'%(mean([r['end'][2] for r in x if r['seat']==s and r['win']]),mean([r['end'][2] for r in x if r['seat']==s and not r['win']]))) for n,x in G])
