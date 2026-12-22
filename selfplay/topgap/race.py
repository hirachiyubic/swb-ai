# 盤面を残して顔を攻める手番：上位と自分の頻度、次の自分の手番で勝てた割合、返しで負けた割合
import json,gzip,pickle,re,collections,multiprocessing as mp,math
US={'swbai-nm-lethal','swbai-teacher-nm'}
def w(a):
    r=a; d=json.load(gzip.open(f"/home/user/w/g/{r['id']}.gz",'rt')); s=r['seat']; me,op=('first','second') if s==0 else ('second','first'); F=d['replayFrames']; T=collections.OrderedDict()
    for l in d['logs']:
        if l['seat']==s and l['actionType'] in('move','end_turn'): T.setdefault(F[l['seq']][me]['turnCount'],[]).append(l)
    last=max(T) if T else 0; tot=max(F[l['seq']][op]['turnCount'] for l in d['logs']); o=[]
    for t,ls in T.items():
        if ls[-1]['actionType']!='end_turn': continue
        i=ls[-1]['seq']; nx=F[i+1] if i+1<len(F) else d['current']; P,Q=nx[me],nx[op]; st=F[ls[0]['seq']]
        fo=lambda X:[c for c in X['board'] if c['type']=='follower']
        face=sum('リーダーを攻撃' in l['description'] for l in ls); trade=sum('攻撃' in l['description'] for l in ls)-face
        thr=sum(c['attack'] or 0 for c in fo(Q)); wall=any('守護' in (c['keywords'] or '') for c in fo(P))
        o.append(dict(us=r['name'] in US,seat=s,t=t,face=face,trade=trade,left=len(fo(Q)),leftatk=thr,wall=wall,life=P['life'],olife=Q['life'],start=len(fo(st[op])),win=r['win'],nextwin=int(r['win'] and last==t+1 and d['logs'][-1]['seat']==s),dead=int(not r['win'] and last==t and d['logs'][-1]['seat']!=s)))
    return o
if __name__=='__main__':
    R=[r for r in pickle.load(open('feat.pkl','rb')) if (r['name'] in US and r['t']>='2026-12-22T14') or (r['name'] not in US and r['R']>=1850)]
    with mp.Pool(2) as P: X=[y for z in P.imap_unordered(w,R,chunksize=20) for y in z]
    pickle.dump(X,open('race.pkl','wb')); m=lambda v:sum(v)/len(v) if v else float('nan')
    for lab,G in (('自分',[x for x in X if x['us']]),('上位',[x for x in X if not x['us']])):
        for tl,f in (('T4-6',lambda x:4<=x['t']<=6),('T7以降',lambda x:x['t']>=7)):
            Y=[x for x in G if f(x) and x['start']>0]; Z=[x for x in Y if x['face']>0 and x['left']>0]; C=[x for x in Y if x['left']==0]
            print(lab,tl,'相手の盤面がある手番',len(Y),'| 残して顔 %.3f (%d) 次で勝ち %.2f 返しで負け %.2f 最終勝率 %.2f 相手体力 %.1f 自体力 %.1f 残した攻撃力 %.1f'%(len(Z)/len(Y),len(Z),m([x['nextwin'] for x in Z]),m([x['dead'] for x in Z]),m([x['win'] for x in Z]),m([x['olife'] for x in Z]),m([x['life'] for x in Z]),m([x['leftatk'] for x in Z])),'| 全処理 %.3f 次で勝ち %.2f 返しで負け %.2f 勝率 %.2f'%(len(C)/len(Y),m([x['nextwin'] for x in C]),m([x['dead'] for x in C]),m([x['win'] for x in C])))
        # 返しの危険：終了時に相手の場の攻撃力が自分の体力の半分以上で守護なし
        Y=[x for x in G if x['t']>=5]; D=[x for x in Y if x['leftatk']>=x['life']/2 and not x['wall']]; print(lab,'T5以降 終了時に場の攻撃力が体力の半分以上・守護なし %.3f'%(len(D)/len(Y)),'返しで負けた手番の、終了時の自体力 %.1f 場の攻撃力 %.1f 守護あり %.2f (%d)'%(m([x['life'] for x in Y if x['dead']]),m([x['leftatk'] for x in Y if x['dead']]),m([x['wall'] for x in Y if x['dead']]),sum(x['dead'] for x in Y)))
