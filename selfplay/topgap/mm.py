# 上位のマリガンを、先後・相手クラス・手札の組み合わせ込みで学ぶ（ロジスティック回帰）。今のクラス別の表と、対局単位の検証で比べる
import pickle,re,collections,numpy as np,random,json
R=pickle.load(open('/home/user/w/feat.pkl','rb')); US={'swbai-nm-lethal','swbai-teacher-nm'}
CLN=['エルフ','ロイヤル','ウィッチ','ドラゴン','ナイトメア','ビショップ','ネメシス']
src=open('/home/user/swb-ai/csharp/src/SwbAi.Core/Decks.cs').read(); TB={int(a):{int(x):int(y) for x,y in re.findall(r'\[(\d{8})\] = (\d)',b)} for a,b in re.findall(r'\[(\d)\] = new Dictionary<int, int> \{(.*?)\}',src)}
import sys; sys.path.insert(0,'/home/user/swb-ai/selfplay'); import search_duel as D
CI={c:i for i,c in enumerate(sorted(D.NIGHTMARE))}; n=len(CI); COST=json.load(open('/home/user/swb-ai/data/cards.json'))['cards']
def feats(hand,seat,cls):  # 1枚ごと
    out=[]; seen=collections.Counter(); S=set(hand)
    for i,c in enumerate(hand):
        seen[c]+=1; v=np.zeros(n*(2+7+1)+n*n)
        if c in CI:
            k=CI[c]; v[k]=1; v[n+k]=2*seat-1; v[2*n+k*7+cls]=1; v[9*n+k]=seen[c]>1
            for o in S-{c}:
                if o in CI: v[10*n+k*n+CI[o]]=1
        out.append(v)
    return out
def table_keep(hand,cls):
    t=TB[cls+1]; k=collections.Counter(); o=[]
    for c in hand:
        ok=k[c]<t.get(c,0); k[c]+=ok; o.append(int(ok))
    return o
def rows(X):
    o=[]
    for r in X:
        if not r['mull'] or r['opp'] not in CLN: continue
        h,kp=r['mull'][0][:4],collections.Counter(r['mull'][1]); y=[]
        for c in h: y.append(int(kp[c]>0)); kp[c]-=y[-1]
        o.append((h,r['seat'],CLN.index(r['opp']),y,r))
    return o
def fit(T,l2=2.0,it=400):
    X=np.array([v for t in T for v in feats(*t[:3])]); y=np.array([q for t in T for q in t[3]],float); w=np.zeros(X.shape[1]); m=np.zeros_like(w); s=np.zeros_like(w)
    for i in range(1,it+1):
        g=X.T@(1/(1+np.exp(-X@w))-y)+l2*w; m=.9*m+.1*g; s=.999*s+.001*g*g; w-=.05*(m/(1-.9**i))/(np.sqrt(s/(1-.999**i))+1e-8)
    return w
def keep(w,h,s,c): return [int(v@w>0) for v in feats(h,s,c)]
if __name__=='__main__':
    T=rows([r for r in R if r['name'] not in US and r['R']>=1900]); random.Random(0).shuffle(T); f=5; a=b=0; pa=pb=tot=0; bs=collections.defaultdict(lambda:[0,0,0])
    for i in range(f):
        te=T[i::f]; tr=[t for j,t in enumerate(T) if j%f!=i]; w=fit(tr)
        for t in te:
            p=keep(w,*t[:3]); q=table_keep(t[0],t[2]); a+=p==t[3]; b+=q==t[3]; q2=bs['先攻' if t[1]==0 else '後攻']; q2[0]+=1; q2[1]+=p==t[3]; q2[2]+=q==t[3]
    print('手札',len(T),'4枚とも一致: 学習版 %.3f 今の表 %.3f'%(a/len(T),b/len(T)),{k:(v[0],round(v[1]/v[0],3),round(v[2]/v[0],3)) for k,v in bs.items()})
    U=rows([r for r in R if r['name']=='swbai-nm-lethal' and r['t']>='2026-12-22T14']); print('自分の実戦が表どおりか',np.mean([table_keep(t[0],t[2])==t[3] for t in U]),len(U))
    np.save('/home/user/w/mull_w.npy',fit(T)); w=np.load('/home/user/w/mull_w.npy'); print('自分の実戦の手札で、上位の残し方と変わる割合',np.mean([keep(w,*t[:3])!=t[3] for t in U]))
