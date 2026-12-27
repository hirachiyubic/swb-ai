# 相手のレートを考えた強さの推定（最尤）と標準誤差。使い方: perf.py ログ...（1 行にまとめるログは , でつなぐ）
import re,math,sys
for a in sys.argv[1:]:
    res,ra={},{}
    for f in a.split(','):
        t=open(f,errors='replace').read()
        res|={g:o=='win' for o,g in re.findall(r'^\S+ \[\d+/\d+\] (\w+) vs .*?game=(\S+)',t,re.M)}; ra|={g:int(r) for g,r in re.findall(r'対局開始 game=(\S+) .*?\((\d+)\) rated',t)}
    p=lambda R,r:1/(1+10**((r-R)/400)); lo,hi=1000,2300
    for _ in range(50):
        R=(lo+hi)/2; lo,hi=(R,hi) if sum(p(R,ra[g]) for g in res)<sum(res.values()) else (lo,R)
    I=sum(p(R,ra[g])*(1-p(R,ra[g])) for g in res)*(math.log(10)/400)**2; print(a.split(',')[0],len(res),sum(res.values()),'推定',round(R),'±',round(I**-.5))
