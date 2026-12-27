# 実戦の1手をエンジンでも打ち、次の盤面が合うか（体力・場の数・土の印・PP・手札）を札ごとに数える
import sys,os,json,gzip,glob,collections
os.environ['SWB_BUNDLE']='/home/user/v4/bundle.json'; sys.path.insert(0,'/home/user/rk/selfplay/replays')
import replay2data as R,swb_core as sc
i=int(sys.argv[1]); sp=R.Spec(); C=collections.defaultdict(collections.Counter); ex=collections.defaultdict(list)
for p in sorted(glob.glob('g9/*.gz'))[i:75:3]:
    d=json.load(gzip.open(p,'rt'));m=d['_meta'];nm=R.H.name_map(d);inv={v:k for k,v in nm.items()};FR={f['seq']:f for f in d['replayFrames']}
    for l in d['logs']:
        s=l['seat']
        if l['actionType']!='move' or not m['exp'][s] or l['seq']+1 not in FR: continue
        want=R.key_of_log(l['description'],nm)
        if not want: continue
        try: g=sc.live_position(sp.build(R.convert_frame(d,l['seq'],s,m['decks'])))
        except Exception: continue
        hit=[x for x in g.legal_actions() if R.key_of_desc(json.loads(sc.describe_action(g,x)))==want]
        if not hit: continue
        n=(want[0],inv.get(want[1],want[1])); g.step(hit[0]); ch=any('choice_kind' in str(sc.describe_action(g,x)) for x in list(g.legal_actions())[:3]) if not g.terminated else False
        try: v=json.loads(sc.summary(g)) if isinstance(sc.summary(g),str) else sc.summary(g)
        except Exception as e: print(repr(e)); sys.exit()
        if not C: print(json.dumps(v,ensure_ascii=False)[:1500])
        f=FR[l['seq']+1]; C[n]['n']+=1; C[n]['_']+=0
        ex[n].append((v,f['first' if s==0 else 'second'],f['second' if s==0 else 'first'],l['description'],ch,FR[l['seq']]))
    if len(C)>3 and len(sys.argv)>2: break
import pickle;pickle.dump({k:v for k,v in ex.items()},open(f'fid{i}.pkl','wb'))
