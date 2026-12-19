# AiRENA 観戦リプレイ → (swb-core 局面, 実際の手) の対応づけ（試作）
import json,re,sys,os,subprocess,collections
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import frame2state as F, hist as H
import swb_core as sc
sc.load_bundle(os.environ.get('SWB_BUNDLE',os.path.join(ROOT,'data/swb_bundle.json')))
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),'..','..'))
BIN=os.environ.get('SWBAI_BIN',os.path.join(ROOT,'csharp/src/SwbAi.Cli/bin/Release/net8.0/swbai'))
class Spec:
    def __init__(s): s.p=subprocess.Popen([BIN,'stdio','--bot','rule'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
    def build(s,state):
        s.p.stdin.write(json.dumps({'type':'build_spec','state':state},ensure_ascii=False)+'\n'); s.p.stdin.flush()
        return s.p.stdout.readline().strip()
def strip(n): return re.sub(r'\(\d+/\d+\)$','',n)
def convert_frame(d, k, seat, decks):
    f=d['replayFrames'][k]; S=['first','second']; Hh=['firstHand','secondHand']
    battle={}
    for s in (0,1):
        battle[S[s]]=F.player(f[S[s]], f[Hh[s]], s==1, decks[s], s==seat)
    hist,_=H.build(d, f['seq']-1)
    return {'gameId':d['gameId'],'status':'playing','phase':'playing','seq':f['seq'],'yourSeat':seat,'isYourTurn':True,
            'battle':dict(battle,current=seat,totalTurns=f['turnCount'],turnLimit=50,winner=None,isDraw=False,isBothLose=False),
            'legalActions':[],'rulesVersion':20,'actionHistory':hist}
def key_of_log(desc, m):
    s=re.sub(r'（.*?）$','',desc)
    g=lambda n: m.get(strip(n))
    if s.endswith('ターン終了'): return ('end_turn',)
    if mm:=re.match(r'(.+)でリーダーを攻撃$',s): return ('attack',g(mm[1]),'leader')
    if mm:=re.match(r'(.+)で(.+)を攻撃$',s): return ('attack',g(mm[1]),g(mm[2]))
    if mm:=re.match(r'(.+)を超進化$',s): return ('super_evolve',g(mm[1]))
    if mm:=re.match(r'(.+)を進化$',s): return ('evolve',g(mm[1]))
    if mm:=re.match(r'(.+)に(.+)を融合$',s): return ('begin_fusion',g(mm[1]))
    if mm:=re.match(r'(.+)をアクト$',s): return ('activate',g(mm[1]))
    if mm:=re.match(r'(.+)をプレイ$',s): return ('play',g(mm[1]))
    return None
def key_of_desc(d):
    t=d.get('type')
    if t=='end_turn': return ('end_turn',)
    if t=='attack':
        tg=d['target']; return ('attack',d.get('attacker'),'leader' if tg.get('zone')=='leader' else tg.get('card'))
    if t in ('evolve','super_evolve','activate','begin_fusion'): return (t,d.get('card'))
    if t in ('play','play_special'): return ('play',d.get('card'))
    return None
def run(path, decks, seats=(0,1), sp=None):
    d=json.load(open(path)); m=H.name_map(d); sp=sp or Spec()
    st=collections.Counter(); rows=[]
    for l in d['logs']:
        if l['actionType'] not in ('move','end_turn') or l['seat'] not in seats: continue
        k=l['seq']  # frame k = 直前の局面
        want=key_of_log(l['description'],m)
        try:
            spec=sp.build(convert_frame(d,k,l['seat'],decks))
            g=sc.live_position(spec)
        except Exception as e:
            st['build_fail']+=1; continue
        acts=g.legal_actions(); hit=[a for a in acts if key_of_desc(json.loads(sc.describe_action(g,a)))==want]
        if not hit: st['nomatch']+=1; continue
        st['ok']+=1
        mk=bytearray(112)
        for a in acts: mk[a]=1
        rows.append((g.observation_v4(), hit[0], l['seat'], bytes(mk)))
    return st, rows
if __name__=='__main__':
    d=json.load(open(sys.argv[1]))
    # デッキ: 引数の JSON（[first_ids, second_ids]）
    decks=json.load(open(sys.argv[2]))
    st,rows=run(sys.argv[1],decks)
    print(dict(st))
