# 上位の残し方を席×クラスの表にする。1枚目・2枚目・3枚目を残すかを、その人たちの割合（全体の割合で少し支える）が半分を超えるかで決める
import pickle,collections,sim2,numpy as np
from sim2 import CL
R=[r for r in pickle.load(open('mull2.pkl','rb')) if r['name']!='swbai-nm-11' and r['opp'] in CL]
C=list(sim2.DECK)
def tab(R,pr=6):
    n=collections.Counter(); k=collections.Counter()
    for r in R:
        hc=collections.Counter(r['H']); kc=collections.Counter(r['K'])
        for c in hc:
            for j in range(1,hc[c]+1):
                for key in ((CL[r['opp']],r['seat']),('*',r['seat'])): n[key,c,j]+=1; k[key,c,j]+=kc[c]>=j
    T={}
    for o in range(1,8):
        for s in (0,1):
            t={}
            for c in C:
                m=0
                for j in (1,2,3):
                    g=(k[('*',s),c,j]+1)/(n[('*',s),c,j]+2); p=(k[(o,s),c,j]+pr*g)/(n[(o,s),c,j]+pr)
                    if p>.5: m=j
                    else: break
                if m: t[c]=m
            T[(o,s)]=t
    return T
if __name__=='__main__':
    e=[]; b=[]
    for f in range(5):
        T=tab([r for i,r in enumerate(R) if hash(r['g'])%5!=f])
        for r in R:
            if hash(r['g'])%5==f:
                q=lambda ks: collections.Counter(c for c,k in zip(r['H'],ks) if k)==collections.Counter(r['K'])
                e.append(q(sim2.tkeep(T[(CL[r['opp']],r['seat'])],r['H']))); b.append(q(sim2.tkeep(sim2.TB[CL[r['opp']]],r['H'])))
    print('完全一致 新%.1f%% 今%.1f%%'%(100*np.mean(e),100*np.mean(b)),len(e))
    T=tab(R); pickle.dump(T,open('top_tab.pkl','wb'))
    nm={10052110:'リリム',10751120:'ラズ',10951120:'中尉',11054120:'グレモ',11002110:'デュナ',10753310:'ライブ',10752110:'キャット',10854120:'セレス',10754110:'徒姫',10952110:'大佐',11054110:'ノク',10954110:'ゲート',10854110:'イツ',10954120:'ガロ',10754120:'マク'}
    for k,t in T.items(): print(sim2.CLN[k[0]-1],'先後'[k[1]],' '.join(nm[c]+str(v) for c,v in t.items()))
