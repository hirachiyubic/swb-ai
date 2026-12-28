# ウィッチ/ネメシス/ナイトメア：負けた最後の相手の番、受けた打点と札
import json,collections,re
G=[json.loads(l) for l in open('/home/user/w/an/games.jsonl')]
print([ (h['actionType'],h.get('moveKind'),h['description'][:60],h['totalTurns']) for h in G[0]['hist'][-6:]])
for a in G:
    if a['cls']==3 and not a['win']:
        l=a['T'][-1]; H=[h['description'].split('（')[0].replace('をプレイ','') for h in a['hist'] if h['seat']!=a['seat'] and h['totalTurns']==l['t']+1 and 'ターン終了' not in h['description']]
        print('後' if a['seat'] else '先',a['opp'][:14],'体力',l['hp'],'自場',len(l['bd']),'敵場',len(l['obd']),'相手手札',l['ohand'],'EP',l['oep'],l['osep'],'|',' / '.join(H)[:260])
