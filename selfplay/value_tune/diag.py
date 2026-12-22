import numpy as np,glob,gzip,json,os,collections,torch,onnx
from onnx import numpy_helper as H
torch.set_num_threads(int(os.environ.get("TH","3")))
C=json.load(open('/home/user/loop/agent_decks.json'))
CLS={'1':'エルフ','2':'ロイヤル','3':'ウィッチ','4':'ドラゴン','5':'ナイトメア','6':'ビショップ','7':'ネメシス'}
def load(D='data',GD='games'):
    X=[];M=[];g=[];cl=[];info=[]
    for i,f in enumerate(sorted(glob.glob('/home/user/loop/'+D+'/*.npz'))):
        z=np.load(f); d=json.load(gzip.open('/home/user/loop/'+GD+'/'+os.path.basename(f)[:-4]+'.json.gz','rt'))
        o=d['_meta']['secondAgentId' if d['_us']==0 else 'firstAgentId']
        c=collections.Counter(str(x)[3] for x in (C.get(o) or [100070]) if str(x)[3]!='0').most_common(1)[0][0]
        X.append(z['obs']);M.append(z['meta']);g+= [i]*len(z['obs']);cl+=[c]*len(z['obs']);info.append((d['gameId'],d['_bot'],d['_meta']['finishedAt'],c))
    return np.concatenate(X),np.concatenate(M).astype(int),np.array(g),np.array(cl),info
class Net(torch.nn.Module):
    def __init__(s,path):
        super().__init__(); m=onnx.load(path); w={i.name:torch.tensor(H.to_array(i).copy()) for i in m.graph.initializer}
        s.a=torch.nn.Linear(1792,2048);s.b=torch.nn.Linear(2048,1024);s.v=torch.nn.Linear(1024,1)
        for l,n in ((s.a,'body.0'),(s.b,'body.2'),(s.v,'value')): l.weight.data=w[n+'.weight'];l.bias.data=w[n+'.bias']
    def feat(s,x): return torch.relu(s.b(torch.relu(s.a(x/DIV))))
    def forward(s,x): return s.v(s.feat(x)).squeeze(-1)
import onnx as _o
_m=_o.load('/home/user/models/ppo_focus_u88114.onnx'); DIV=float(H.to_array(_m.graph.node[0].attribute[0].t))
def pred(n,X): 
    with torch.no_grad(): return torch.cat([n(torch.tensor(X[i:i+2048]).float()) for i in range(0,len(X),2048)]).numpy()
if __name__=='__main__':
    X,M,g,cl,info=load(); y=M[:,1]; us=M[:,2]
    print('div',DIV,X.shape)
    def rep(z,name):
        v=np.tanh(z); p=np.clip((v+1)/2,1e-4,1-1e-4); t=(y+1)/2
        print(name,'logloss %.4f acc %.3f brier %.4f'%(-(t*np.log(p)+(1-t)*np.log(1-p)).mean(),((v>0)==(y>0)).mean(),((p-t)**2).mean()))
    for nm in ('ppo_focus_u88114','fc_allclass_v1'):
        z=pred(Net(f'/home/user/models/{nm}.onnx'),X); rep(z,nm)
        if nm.startswith('ppo'): Z=z
    v=np.tanh(Z); s=np.where(us==1,1,-1); vu=v*s; yu=y*s  # こちらから見た予測と結果
    print('こちら視点の予測-結果（プラスは楽観）')
    for c in '1234567': k=cl==c; print(CLS[c],len(set(g[k])),'局 予測%.2f 結果%.2f 差%+.2f'%(vu[k].mean(),yu[k].mean(),(vu-yu)[k].mean()))
    T=M[:,3]
    for a,b in ((0,6),(6,10),(10,14),(14,99)): k=(T>a)&(T<=b); print('T',a,b,k.sum(),'予測%.2f 結果%.2f |acc %.3f'%(vu[k].mean(),yu[k].mean(),((v>0)==(y>0))[k].mean()))
    for a in np.arange(-1,1,.25): k=(vu>=a)&(vu<a+.25); print('予測帯 %.2f'%a,k.sum(),'結果 %.2f'%yu[k].mean())
    for nm,j in (('手番の手札',6),('手番の盤面',7),('相手の盤面',8)):
        for q in (0,1,2,3,4,5,6,7,8): 
            k=M[:,j]==q
            if k.sum()>60: print(nm,q,k.sum(),'予測%.2f 結果%.2f'%(v[k].mean(),y[k].mean()))
