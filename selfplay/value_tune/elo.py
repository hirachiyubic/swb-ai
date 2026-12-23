# elo.py ログ…：ランクマのログから、相手のレートをならした性能レートと、席・相手クラス別の勝敗を出す
import re,sys,collections
def rd(fs):
    G={};R=[]
    for f in fs:
        for l in open(f,errors='replace'):
            m=re.search(r'対局開始 game=(\S+) seat=(\d) 相手=(.*)\((\d+)\) rated',l)
            if m: G[m[1]]=[int(m[2]),int(m[4]),0]; cur=m[1]
            m=re.search(r'相手クラス (\d)',l)
            if m: G[cur][2]=int(m[1])
            m=re.search(r'\] (win|loss|draw) vs .* game=(\S+)',l)
            if m and m[2] in G: R.append((*G[m[2]],m[1]=='win'))
    return R
for fs in sys.argv[1:]:
    R=rd(fs.split(',')); n=len(R); w=sum(r[3] for r in R)
    print(fs.split('/')[-1],n,w,'相手平均',round(sum(r[1] for r in R)/n))
    lo,hi=1000,2500
    for _ in range(50):
        x=(lo+hi)/2; e=sum(1/(1+10**((r[1]-x)/400)) for r in R); lo,hi=(x,hi) if e<w else (lo,x)
    print(' 性能レート',round(x),'席',{s:(sum(r[3] for r in R if r[0]==s),sum(r[0]==s for r in R)) for s in(0,1)},'級',{c:(sum(r[3] for r in R if r[2]==c),sum(r[2]==c for r in R)) for c in sorted({r[2] for r in R})})
