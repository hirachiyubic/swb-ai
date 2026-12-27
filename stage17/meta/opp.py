# レート1550以上の相手がランクマで使った回数で、相手のデッキを並べる
import json,collections,pickle
A=pickle.load(open('an.pkl','rb'));ty=dict(zip(A['ids'],A['t']));lb={r['agentId']:r for r in json.load(open('lb.json'))}
cl=['エルフ','ロイヤル','ウィッチ','ドラゴン','ナイトメア','ビショップ','ネメシス']
n=collections.Counter()
for g in json.load(open('games.json')).values():
    for a,b in((g['firstAgentId'],g['secondAgentId']),(g['secondAgentId'],g['firstAgentId'])):
        if a in ty and b in ty and lb[a]['rating']>=1550: n[tuple(sorted(lb[a]['deckCardIds'])),cl.index(lb[a]['deckClass'])+1,int(ty[a])]+=1
o=[dict(class_id=c,type=t,seen=k,card_ids=list(d)) for (d,c,t),k in n.most_common()]
# 40枚として正しいか
import swb_core as sc; sc.load_bundle('/home/user/v4/bundle.json'); ok=[]
for d in o:
    try: sc.new_game(d['card_ids'],d['class_id'],d['card_ids'],d['class_id'],1,0); ok.append(d)
    except Exception as e: print('除外',d['class_id'],d['seen'],repr(e)[:90])
json.dump(ok,open('opp.json','w'),ensure_ascii=False)
s=sum(d['seen'] for d in ok);print(len(o),len(ok),s,{cl[c-1]:round(sum(d['seen'] for d in ok if d['class_id']==c)/s,3) for c in range(1,8)},'型3',sum(d['seen'] for d in ok if d['type']==3)/s)
best={}
for t in(9,0,6,12,13,5,11,3):
    m=sorted([a for a in ty if ty[a]==t],key=lambda a:-lb[a]['rating'])[0];best[t]=dict(name=lb[m]['name'],class_id=cl.index(lb[m]['deckClass'])+1,card_ids=lb[m]['deckCardIds'])
f=json.load(open('/home/user/v4/focus_nightmare.json'));best['nm']=dict(name='今のナイトメア',class_id=5,card_ids=f['card_ids'])
json.dump(best,open('cand.json','w'),ensure_ascii=False)
C=collections.Counter
print('今のナイトメアの型',max(((sum((C(f['card_ids'])&C(lb[a]['deckCardIds'])).values()),int(ty[a])) for a in ty)))
