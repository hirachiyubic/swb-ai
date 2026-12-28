# 学習・測定用の focus を作る：相手は 12/26 以降にレート1500以上の人が実際に使ったデッキを、使った回数のまま（人形ネメシスを増やさない）
src=open('meta3.py').read().split("n=np.zeros(K)")[0]; exec(src)
import sys; sys.path.insert(0,'/home/user/w/code')
import swb_core as sc; sc.load_bundle('/home/user/w/code/bundle.json')
order=list(lb); LL=list(lb.values()); q=collections.Counter()
for (k,s),t in T.items():
    a=G[k][('firstAgentId','secondAgentId')[s]]
    if t>=0 and a in lb and lb[a]['rating']>=1500:
        i=order.index(a)
        m=-memo[k,s][1] if (k,s) in memo and k in S else i if lists[i][1]==t else next(j for j,(L,u) in enumerate(lists) if u==t)
        q[tuple(sorted(lists[m][0].elements())),cl.index(LL[m]['deckClass'])+1,t]+=1
tot=sum(q.values()); opp=[]
for (d,c,t),v in q.most_common():
    if v<15: continue
    sc.new_game(list(d),c,list(d),c,1,0); opp.append(dict(class_id=c,seen=v,type=int(t),card_ids=list(d)))
print('使った席',tot,'デッキ',len(opp),'残した割合',round(sum(o['seen'] for o in opp)/tot,3))
s=sum(o['seen'] for o in opp);print({c:round(sum(o['seen'] for o in opp if o['class_id']==i+1)/s,3) for i,c in enumerate(cl)})
N={r['name']:r for r in LL}
P=dict(elf_dust='ダストデイズエルフ_Tredsred',elf_tempo='テンポエルフ_Tredsred',royal_enhance='エンハンスロイヤル_Tredsred',royal_pirate='海賊ロイヤル_Tredsred',witch_spell='スペルウィッチ_Tredsred',witch_spell2='SVWB-Gen9-SpellRune',witch_chimera='キマイラウィッチ_Tredsred',dragon_face='フェイスドラゴン_Tredsred',dragon_ramp='ランプドラゴン_Tredsred',nightmare_aggro='アグロナイトメア_Tredsred',bishop_amulet='アミュレットビショップ_Tredsred',bishop_amulet2='インムインムシャドバ調査隊調査隊',bishop_rabbit='兎ビショップ_Tredsred',nemesis_doll='魔念まいら オーキス1号')
for f,n in P.items():
    r=N[n]; c=cl.index(r['deckClass'])+1; d=sorted(r['deckCardIds']); sc.new_game(d,c,d,c,1,0)
    json.dump(dict(name=n,class_id=c,card_ids=d,source='SV AiRENA シーズン11 の公開対戦（2026-12-26〜28 午前、レート1500以上）で実際に使われたデッキと回数。seen は回数のまま',opponents=opp),open(f'/home/user/w/code/focus_{f}.json','w'),ensure_ascii=False)
old=json.load(open('/home/user/w/code/focus_nightmare6.json'));json.dump({**old,'opponents':opp},open('/home/user/w/code/focus_nm6_now.json','w'),ensure_ascii=False)
