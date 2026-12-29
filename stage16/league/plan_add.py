import json,sys
f=sys.argv[1]; p=json.load(open(f)); T='/mnt/project-files/cpu_league/models/'
o=[d for d in p['order'] if d not in('witch_hunter','nightmare_r')]; i=o.index('nightmare_aggro')+1; p['order']=o[:i]+['witch_hunter','nightmare_r']+o[i:]
p['stages']={'witch_hunter':dict(title='スペルウィッチ（ナイトメア狙い）',once=True,**{'from':'witch_spell','for':['nightmare']},league=['nightmare'],gate='league',strong=0.02,set=dict(league_decks=1.0,league_frac=0.8,past_frac=0.2,foes=[T+'nightmare_c01.pt','nm6.pt','v4.pt'])),
 'nightmare_r':dict(title='ミッドレンジナイトメア（鍛え直し）',member='nightmare',once=True,mult=dict(witch_hunter=3,nemesis_doll=3),set=dict(league_decks=0.5))}
p.setdefault('changes',[]).append({"from":"c01_witch_hunter","why":"ナイトメアだけを狙うウィッチと、ナイトメアの鍛え直しを追加（本人がカードで選択）"})
open(f,'w').write(json.dumps(p,ensure_ascii=False,indent=1))
