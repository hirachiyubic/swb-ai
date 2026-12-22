import pickle,json
C=json.load(open('/home/user/swb-ai/data/cards.json'))['cards']; O=pickle.load(open('same.pkl','rb'))
def cost(p,t): return sum((2 if k==10952110 and t+1<6 else C.get(str(k),[0])[0])*n for k,n in p.items())
Y=[o for o in O if o['canx']]; a=[cost(o['ptop'],o['t'])>o['t'] for o in Y]; b=[cost(o['pbot'],o['t'])>o['t'] for o in Y]
print(len(Y),'上位: ログの使用',sum(o['top']['xp'] for o in Y),'費用超過',sum(a),'| BOT 予約',sum(o['bot']['xp'] for o in Y),'費用超過',sum(b),'BOTだけ',sum(y and not o['top']['xp'] for o,y in zip(Y,b)),'上位だけ',sum((not y) and o['top']['xp'] for o,y in zip(Y,b)))
for o,x,y in zip(Y,a,b): print(o['t'],o['top']['xp'],int(x),int(y),end=' ; ')
