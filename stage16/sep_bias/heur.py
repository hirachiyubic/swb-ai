import sys,json,random,numpy as np
import swb_core as sc; sc.load_bundle('tok/bundle.json')
f=json.load(open('tok/focus_nightmare.json')); D=json.load(open('tok/decks15.json'))['decks']
random.seed(3); T=sc.Teacher(worlds=2,beam=8,reply=False,seed=0)
R=[]
for k in range(25):
  d=D[k%len(D)]; g=sc.new_game(sorted(f['card_ids']),5,sorted(d['card_ids']),d['class_id'],k,k%2); last=-1
  while not(g.terminated or g.truncated):
    if g.turn!=last and g.turn>=8 and (g.decision_player() if callable(g.decision_player) else g.decision_player)==0:
      last=g.turn; a=json.loads(sc.live_view(g,0)); q=[]
      try:
        for s in(0,1,2): a['me']['super_evo']=s; q.append(T.analyze(sc.live_position(json.dumps(a))))
      except Exception as e: print(str(e)[:100]); break
      if not R: print(str(q[1])[:900])
      R.append(q)
    g.step(random.choice(list(g.legal_actions())))
print(len(R))
for s in(0,1):
  d=[dict(q[s+1]['q']).get(0)-dict(q[s]['q']).get(0) for q in R if 0 in dict(q[s]['q']) and 0 in dict(q[s+1]['q'])]
  d=[x for x in d if abs(x)<.9]; print(s,'→',s+1,'END_TURN',len(d),np.mean(d),np.median(d),np.percentile(d,[10,90]))
