import sim2,random,collections,os,pickle
_r=random.Random()
def X(H,s,c): return [_r.random()<.5 for _ in H]
K={'T':lambda H,s,c: sim2.tkeep(sim2.TB[c],H),'X':X}
if os.path.exists('top_tab.pkl'):
    TT=pickle.load(open('top_tab.pkl','rb')); K['M']=lambda H,s,c: sim2.tkeep(TT[(c,s)],H)
if os.path.exists('xfit.pkl'):
    import xfit; XM=pickle.load(open('xfit.pkl','rb')); K['B']=lambda H,s,c: xfit.best(XM,H,s,c)
if os.path.exists('first_tab.pkl'):
    FT=pickle.load(open('first_tab.pkl','rb')); K['F']=lambda H,s,c: sim2.tkeep(sim2.TB[c] if s else FT[c],H)
