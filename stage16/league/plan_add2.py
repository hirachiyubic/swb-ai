import json,sys
f=sys.argv[1]; p=json.load(open(f)); T='/mnt/project-files/cpu_league/models/'; N=['nemesis_hunter','nightmare_r2']
o=[d for d in p['order'] if d not in N]; i=o.index('witch_chimera')+1; p['order']=o[:i]+N+o[i:]
p['stages']['nemesis_hunter']=dict(title='人形ネメシス（ナイトメア狙い）',once=True,**{'from':'nemesis_doll','for':['nightmare']},league=['nightmare'],gate='league',strong=0.02,set=dict(league_decks=1.0,league_frac=0.8,past_frac=0.2,foes=[T+'nightmare_r_c01.pt','nm6.pt','v4.pt']))
p['stages']['nightmare_r2']=dict(title='ミッドレンジナイトメア（鍛え直し2）',member='nightmare',once=True,**{'if':'nemesis_hunter'},mult=dict(nemesis_hunter=3,nemesis_doll=2,witch_hunter=2),extra=dict(nemesis_doll=4000,nemesis_hunter=4000,witch_hunter=2000,witch_spell=2000,witch_chimera=2000),set=dict(league_decks=0.5))
p.setdefault('changes',[]).append({"from":"c01_nemesis_hunter","why":"ナイトメアだけを狙う人形ネメシスと、はっきり強くなったときだけのナイトメアの鍛え直しを追加（コーディネーターの判断。本人の承認ではない）"})
open(f,'w').write(json.dumps(p,ensure_ascii=False,indent=1))
