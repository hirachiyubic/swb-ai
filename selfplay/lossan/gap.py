# 打ち直し（相手の席も BOT2 が打つ）の「そのまま」の勝率と、同じ対局の実戦の勝率を、相手のクラスごとに比べる： gap.py 出力.json…
import sys,json,pickle,collections
CL=' エルフ ロイヤル ウィッチ ドラゴン ナイトメア ビショップ ネメシス'.split(' ')
R={r['id']:r for r in pickle.load(open('/tmp/R.pkl','rb'))}  # values.py の出力
T=collections.defaultdict(lambda:collections.defaultdict(list))
for f in sys.argv[1:]:
    for c,g,u,a,b in json.load(open(f)):
        if u and g in R and R[g]['seat']==1: T[R[g]['cls']][g]+=[a,b]; T[0][g]+=[a,b]
def ms(v): m=sum(v)/len(v); return m,(sum((x-m)**2 for x in v))**.5/len(v)
for k in sorted(T):
    x=T[k]; d=[sum(v)/len(v)-R[g]['win'] for g,v in x.items()]
    print(CL[k] or '全体',len(x),'局 打ち直し%.2f 実戦%.2f 差%+.2f±%.2f'%(ms([sum(v)/len(v) for v in x.values()])[0],ms([R[g]['win'] for g in x])[0],*ms(d)),'相手の平均レート%.0f'%ms([R[g]['Ro'] for g in x])[0])
