src=open('an2.py').read().split("use=[k for k")[0]; exec(src)
import swb_core as sc; sc.load_bundle('/home/user/v4/bundle.json')
cn={r['deckClass']:cl.index(r['deckClass'])+1 for r in lb.values()}
LC=[cn[r['deckClass']] for r in lb.values()]; assert len(LC)==len(lists)
q=collections.Counter()
for (k,s),t in T.items():
    a=G[k][('firstAgentId','secondAgentId')[s]]
    if G[k]['finishedAt'][:10]>='2026-12-26' and a in lb and lb[a]['rating']>=1500 and t>=0:
        # その席の一番近い一覧（調べた対局はその札、間の対局は今の登録か同じ型の代表）
        if k in S: label(k,s); n=-memo[k,s][1]
        else: n=list(lb).index(a) if lists[list(lb).index(a)][1]==t else next(i for i,(L,u) in enumerate(lists) if u==t)
        q[tuple(sorted(lists[n][0].elements())),LC[n],t]+=1
tot=sum(q.values());nem=sum(v for (d,c,t),v in q.items() if t==3);print(tot,'型3',nem/tot,len(q))
opp=[dict(class_id=c,seen=v,type=int(t),card_ids=list(d)) for (d,c,t),v in q.most_common() if v>=15]
s3=sum(o['seen'] for o in opp if o['type']==3);so=sum(o['seen'] for o in opp)-s3
for o in opp:
    o['games']=o['seen']; o['seen']=round(o['seen']/(s3 if o['type']==3 else so)*5000,1)   # ネメシスを半分に
for o in opp: sc.new_game(o['card_ids'],o['class_id'],o['card_ids'],o['class_id'],1,0)
cand=json.load(open('cand.json'))
for key,name,cid,out in(('9','キマイラウィッチ',3,'chimera'),('6','ミッドレンジナイトメア（徒姫・グレモリー型）',5,'nightmare6'),('12','フェイスドラゴン',4,'dragon')):
  assert cand[key]['class_id']==cid
  json.dump(dict(name=name,class_id=cid,card_ids=sorted(cand[key]['card_ids']),source='SV AiRENA の公開対戦（2026-12-26〜27、レート1500以上）で実際に使われたデッキと回数（games）。seen は配る割合で、流行の人形ネメシス（type 3）を半分に増やしてある',opponents=opp),open(f'focus_{out}.json','w'),ensure_ascii=False)
print(len(opp),collections.Counter({cl[c-1]:sum(o['seen'] for o in opp if o['class_id']==c) for c in range(1,8)}))
