import re,sys,json,collections,urllib.request as u
K={1:'エルフ',2:'ロイヤル',3:'ウィッチ',4:'ドラゴン',5:'ナイトメア',6:'ビショップ',7:'ネメシス'}
c=collections.defaultdict(lambda:[0,0]); st=collections.defaultdict(lambda:[0,0]); k=s=r=None
for f in sys.argv[1:]:
    for l in open(f):
        if m:=re.search(r'対局開始 game=\S+ seat=(\d) 相手=.*\((\d+)\)',l): s,r=m[1],int(m[2])
        elif m:=re.search(r'マリガン: 相手クラス (\d)',l): k=int(m[1])
        elif m:=re.search(r'\[\d+/\d+\] (win|loss)',l):
            for d,x in((c,K[k]),(st,'先攻' if s=='0' else '後攻'),(st,'相手1600以上' if r>=1600 else '相手1600未満')): d[x][m[1]=='loss']+=1
print(dict(c),dict(st))
