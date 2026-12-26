import numpy as np
z=np.load('/mnt/project-files/replays_s11/moves_s11_20261224.npz'); H=z['X'][:,:1792]; Y=z['Y']; S=np.load('d1.npz')['X']
g=Y[:,0]; first=H[:,5]==1; print('席の印と一致',(first==(Y[:,4]==1)).mean(),(first==(Y[:,4]==0)).mean())
for lo,hi in ((1500,1600),(1600,1700),(1700,2100)):
    for s in (1,0):
        k=(first==bool(s))&(Y[:,6]>=lo)&(Y[:,6]<hi); u,i=np.unique(g[k]*1000+Y[k,2],return_index=True); r=Y[k,5][i]; print(lo,'先' if s else '後',len(r),'勝率',(r==1).mean().round(3))
names={2:'turn',28:'自turn',12:'PP',13:'最大PP',15:'EP',16:'SEP',53:'進化解禁',54:'進化待ち',55:'超待ち',21:'手札',22:'相手手札',19:'山札'}
for s in (1,0):
    print('=== ', '先攻' if s else '後攻')
    for t in range(1,9):
        out=[]
        for X in (H,S):
            k=(X[:,5]==s)&(X[:,4]==1)&(X[:,3]==1)&(X[:,28]==t); Q=X[k]
            out.append(f"n{len(Q)} turn{Q[:,2].mean():.1f} maxPP{Q[:,13].mean():.2f} EP{Q[:,15].mean():.2f} SEP{Q[:,16].mean():.2f} 解禁{np.bincount(Q[:,53]&3,minlength=4)/max(1,len(Q))} 待{Q[:,54].mean():.2f}/{Q[:,55].mean():.2f} 手{Q[:,21].mean():.2f} 相{Q[:,22].mean():.2f} 山{Q[:,19].mean():.1f} exPP可{(Q[:,30]>>4&1).mean():.2f} pend{(Q[:,30]>>5&1).mean():.2f} 再{(Q[:,30]>>7&1).mean():.2f} 使用済{(Q[:,1662]&1).mean():.2f}")
        print(t,'棋譜',out[0]); print(' ','学習',out[1])
