import json,sys,os,collections

KW={'守護':1,'疾走':2,'突進':4,'必殺':8,'ドレイン':16,'バリア':32,'オーラ':128,'威圧':256,'潜伏':512}
def kw(s): return sum(v for k,v in KW.items() if s and k in s)
NM=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','data','opponent_decks.json')))['decks']
def deck_of(name):
    return {'nightmare':NM[12]['card_ids'],'nemesis':NM[18]['card_ids']}[name]
# 手札の cost は、値下げなどを入れた後のコスト（スペルブーストの回数は入っていない）。元のコストとの差を costModifier で渡す
COST={int(c['card_id']):c['cost'] for c in json.load(open(os.environ.get('SWB_BUNDLE',os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','data','swb_bundle.json'))))['cards']}
def ref(i): return {'cardId':i,'form':'base'}
def player(p, hand, is_second, init, me):
    board=[]
    for c in p['board']:
        t=c['type']
        b={'type':t,'card':ref(c['cardId']),'attack':c['attack'] or 0,'maxDefense':c['maxDefense'] or 0,
           'damage':(c['maxDefense'] or 0)-(c['defense'] or 0),'isEvolved':c['isEvolved'],'isSuperEvolved':c['isSuperEvolved'],
           'playedThisTurn':c['playedThisTurn'],'attacksThisTurn':c['attacksThisTurn'],'cantAttack':c['cantAttack'],
           'keywords':kw(c['keywords']),'abilitiesLost':False,'lastWordLost':False,'countdown':c.get('countdown'),'stackCount':c.get('stackCount'),'actedThisTurn':c.get('actedThisTurn')}
        board.append({k:v for k,v in b.items() if v is not None})
    out={'isSecond':is_second,'life':p['life'],'maxLife':p['maxLife'],'maxPp':p['maxPp'],'pp':p['pp'],'turnCount':p['turnCount'],
         'ep':p['ep'],'sep':p['sep'],'evolvedThisTurn':False,'extraPpEarlyUsed':False,'extraPpLateUsed':False,'extraPpUsedThisTurn':False,
         'extraPpSpentThisTurn':False,'attackedLeaderThisTurn':False,'attackedLeaderPrevTurn':False,'combo':p['combo'],'rally':p['rally'],
         'handCount':p['handCount'],'deckCount':p['deckCount'],'graveyardCount':p['graveyardCount'],'banishedCount':p['banishedCount'],
         'destroyedCountAtTurnStart':len(p['destroyedFollowerCardIds']),'initialDeck':[ref(i) for i in init],
         'destroyedFollowers':[ref(i) for i in p['destroyedFollowerCardIds']],'publicSpent':[],'board':board,
         'crests':[] if os.environ.get('NOCREST') else [{'definition':'クレスト：'+c['name'],'countdown':c['countdown'],'stage':c['stage'],'faith':c['faith'],'usedThisTurn':bool(c.get('usedThisTurn'))} for c in (p.get('crests') or [])]}
    if me:
        out['hand']=[{'card':ref(h['cardId']),'boosts':h['boosts'],'costModifier':h['cost']-COST[h['cardId']] if h['cardId'] in COST else 0,'tempCostDelta':0,'atkMod':h['atkMod'],'defMod':h['defMod'],'kwMod':0,'fused':h.get('fused',False),'fusedThisTurn':h['fusedThisTurn']} for h in hand]
        rest=collections.Counter(init); 
        for h in hand: rest[h['cardId']]-=1
        for c in p['board']: rest[c['cardId']]-=1
        for i in p['destroyedFollowerCardIds']: rest[i]-=1
        pool=[i for i,n in sorted(rest.items()) for _ in range(max(n,0))]
        out['deck']=[{'card':ref(i)} for i in pool[:p['deckCount']]]
    return out
def convert(spec, frame_idx, my_seat, my_deck, opp_deck):
    d=json.load(open(spec)); f=d['replayFrames'][frame_idx]
    seats=['first','second']; hands=['firstHand','secondHand']
    battle={}
    for s in (0,1):
        me=(s==my_seat)
        battle[seats[s]]=player(f[seats[s]], f[hands[s]], s==1, deck_of(my_deck if me else opp_deck), me)
    return {'gameId':d['gameId'],'status':'playing','phase':'playing','seq':f['seq'],'yourSeat':my_seat,'isYourTurn':True,
            'battle':dict(battle,current=my_seat,totalTurns=f['turnCount'],turnLimit=50,winner=None,isDraw=False,isBothLose=False),
            'legalActions':[],'rulesVersion':20,'actionHistory':[]}
if __name__=='__main__':
    st=convert(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],sys.argv[5])
    print(json.dumps({'type':'build_spec','state':st},ensure_ascii=False))
