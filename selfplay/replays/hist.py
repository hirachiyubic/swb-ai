import json,re,sys
def name_map(d):
    m={}
    for f in d['replayFrames']:
        for s in ('first','second'):
            for c in f[s]['board']: m[c['name']]=c['cardId']
        for h in ('firstHand','secondHand'):
            for c in f[h] or []: m[c['name']]=c['cardId']
    return m
def strip(n): return re.sub(r'\((\d+/\d+|コスト\d+)\)$','',n)
def build(d, upto_seq):
    m=name_map(d); hist=[]; miss=set()
    frames={f['seq']:f for f in d['replayFrames']}
    def ref(n):
        n=strip(n)
        if n not in m: miss.add(n); return None
        return {'cardId':m[n],'form':'base'}
    for l in d['logs']:
        if l['seq']>upto_seq: break
        if l['actionType'] not in ('move','end_turn'): continue
        f=frames.get(l['seq']+1) or frames.get(l['seq'])
        seat=l['seat']; ptc=f['first' if seat==0 else 'second']['turnCount']
        e={'seq':len(hist),'totalTurns':f['turnCount']-1,'playerTurnCount':ptc,'seat':seat,'actionType':l['actionType'],'moveKind':None,'card':None,'targetCard':None,'description':l['description']}
        s=re.sub(r'（.*?）$','',l['description'])
        if l['actionType']=='move':
            if mm:=re.match(r'(.+)でリーダーを攻撃$',s): e['moveKind']='AttackLeader'; e['card']=ref(mm[1])
            elif mm:=re.match(r'(.+)で(.+)を攻撃$',s): e['moveKind']='Attack'; e['card']=ref(mm[1]); e['targetCard']=ref(mm[2])
            elif mm:=re.match(r'(.+)を超進化$',s): e['moveKind']='SuperEvolve'; e['card']=ref(mm[1])
            elif mm:=re.match(r'(.+)を進化$',s): e['moveKind']='Evolve'; e['card']=ref(mm[1])
            elif mm:=re.match(r'(.+)に(.+)を融合$',s): e['moveKind']='Fuse'; e['card']=ref(mm[1]); e['fuseCount']=1
            elif mm:=re.match(r'(.+)をアクト$',s): e['moveKind']='Act'; e['card']=ref(mm[1])
            elif mm:=re.match(r'(.+)をプレイ$',s): e['moveKind']='Play'; e['card']=ref(mm[1])
            else: miss.add('?'+s)
        hist.append(e)
    return hist, miss
if __name__=='__main__':
    d=json.load(open(sys.argv[1])); h,miss=build(d, 10**9); print(len(h), miss)
