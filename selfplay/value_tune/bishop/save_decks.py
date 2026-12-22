import json, os, re, sys, urllib.request, collections
log, out = sys.argv[1], sys.argv[2]
key = os.environ['SVA_USER_KEY']; base = 'https://api.sv-ai-arena.dev'
rows = []
CLS = {'1':'エルフ','2':'ロイヤル','3':'ウィッチ','4':'ドラゴン','5':'ナイトメア','6':'ビショップ','7':'ネメシス'}
for line in open(log, encoding='utf-8'):
    m = re.search(r'\[(\d+)/\d+\] (\w+) vs (.+?) turns=(\d+) game=(\S+)', line)
    if not m: continue
    n, res, opp, turns, gid = m.groups()
    req = urllib.request.Request(f'{base}/api/games/{gid}/state', headers={'X-Api-Key': key, 'X-Agent-Index': '6'})
    st = json.load(urllib.request.urlopen(req, timeout=30))
    seat = st['yourSeat']; b = st['battle']; o = b['second'] if seat == 0 else b['first']
    cnt = collections.Counter(); names = {}
    for c in o.get('initialDeck', []):
        cnt[c['cardId']] += 1; names[c['cardId']] = c.get('name')
    rows.append({'n': int(n), 'result': res, 'opponent': opp, 'turns': int(turns), 'game': gid,
                 'seat_we': 'first' if seat == 0 else 'second', 'class': CLS.get(collections.Counter(str(c['cardId'])[3] for c in o.get('initialDeck', []) if str(c['cardId'])[3] != '0').most_common(1)[0][0] if o.get('initialDeck') else '0'),
                 'cards': [{'cardId': k, 'name': names[k], 'count': v} for k, v in sorted(cnt.items())]})
json.dump(rows, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(len(rows), 'games;', collections.Counter(r['class'] for r in rows))
