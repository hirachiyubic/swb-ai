"""ナイトメア（nightmare6）でランクマを打つ道具一式。同じコマンドを何度打っても安全。
  python3 rank.py setup          準備（.NET とボット本体。3 分ほど）
  python3 rank.py start [戦数]   裏で始める（既定 40。止まっていれば続きから）
  python3 rank.py watch [分]     見守る（既定 9 分。止まっていたら始め直す。記録を共有フォルダへ写す）
  python3 rank.py stats          成績
  python3 rank.py stop           いまの試合が終わったら止める"""
import collections, datetime, fcntl, json, math, os, re, shutil, socket, subprocess, sys, tarfile, time
AGENT, TAG = 12, os.environ.get('RUN', 'token_nm6_roll40_20261229b')
KIT = os.path.dirname(os.path.abspath(__file__)); W = os.path.expanduser('~/rank_nm6'); R = f'{W}/{TAG}'; OUT = f'{os.path.dirname(KIT)}/{TAG}'
BOT = f'{W}/botroll'; TAR = '/mnt/project-files/ranked_decks/token_nm6_roll_20261228/bot_nm6_roll.tar.gz'
ARGS = '--worlds 4 --beam 16 --value-model token_nm6_policy.tkn --value-alpha 1 --search lethal_nodes=1000000,lethal_worlds=8,lethal_ms=30000,node_cap=80000,threads=2,roll_worlds=64,roll_depth=2,policy_mulligan=1'.split()
now = lambda f='%H:%M': (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=9)).strftime(f)
LOG = f'{R}/log'
text = lambda: open(LOG, errors='replace').read() if os.path.exists(LOG) else ''
done = lambda: {g: o for o, g in re.findall(r'^\S+ \[1/1\] (\w+) vs .*?game=(\S+)', text(), re.M)}
def env(): return {**os.environ, 'SVA_API_KEY': os.environ['SVA_USER_KEY'], 'SVA_AGENT_INDEX': str(AGENT)}
def agents(): return subprocess.run(['dotnet', 'swbai.dll', 'agents'], cwd=BOT, env=env(), capture_output=True, text=True).stdout
def rating():
    for _ in range(3):
        if m := re.search(rf'^#{AGENT} .*?(rating=\d+ \S+)', agents(), re.M): return m[1]
        time.sleep(3)
    return '?'
def alive():
    f = open(f'{R}/lock', 'a')
    try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); return False
    except OSError: return True
def beat():
    os.makedirs(OUT, exist_ok=True); open(f'{OUT}/running.json', 'w').write(json.dumps({'host': HOST, 'time': time.time()}))
HOST = socket.gethostname() + open('/proc/sys/kernel/random/boot_id').read()[:8]
def other():
    try: b = json.load(open(f'{OUT}/running.json')); return b['host'] != HOST and time.time() - b['time'] < 1200
    except (OSError, ValueError): return False
def setup():
    if 'avx512_bf16' not in open('/proc/cpuinfo').read(): sys.exit('このマシンの CPU では動きません（avx512_bf16 が無い）')
    if not os.environ.get('SVA_USER_KEY'): sys.exit('環境変数 SVA_USER_KEY がありません')
    if 'NETCore.App 8.' not in (subprocess.run(['dotnet', '--list-runtimes'], capture_output=True, text=True).stdout if shutil.which('dotnet') else ''):
        s = [] if os.getuid() == 0 else ['sudo']
        subprocess.run([*s, 'apt-get', 'update', '-qq'], check=False); subprocess.run([*s, 'apt-get', 'install', '-y', '-qq', 'dotnet-runtime-8.0'], check=True, stdout=subprocess.DEVNULL)
    if not os.path.exists(f'{BOT}/ready'):
        os.makedirs(W, exist_ok=True); tarfile.open(TAR).extractall(W, filter='data'); open(f'{BOT}/ready', 'w').close()
    os.makedirs(f'{R}/states', exist_ok=True)
    a = [l for l in agents().splitlines() if l.startswith(f'#{AGENT} ')]
    print('準備できました。使う枠:', a[0][:150] if a else '見つかりません')
def loop(goal):
    lk = open(f'{R}/lock', 'a')
    try: fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError: return
    fails = 0
    while len(done()) < goal and fails < 15 and not os.path.exists(f'{R}/stop'):
        k = len(done()); beat()
        with open(LOG, 'a') as f:
            p = subprocess.Popen(['dotnet', 'swbai.dll', 'play', '--games', '1', '--bot', 'teacher', '--state-dir', f'{R}/states', *ARGS], cwd=BOT, env=env(), stdout=f, stderr=f, stdin=subprocess.DEVNULL)
            t = time.time()
            while p.poll() is None:
                time.sleep(2)
                if int(time.time()) % 60 < 2: beat()
                if time.time() - t > 5400: p.kill()
        if len(done()) <= k: fails += 1; time.sleep(8)
        else:
            fails = 0; last = re.findall(r'^\S+ \[1/1\] (.*)$', text(), re.M)[-1]
            open(f'{R}/ratings', 'a').write(f'{now()} {len(done())}局 {rating()} {last[:90]}\n')
    copy(); os.path.exists(f'{OUT}/running.json') and os.remove(f'{OUT}/running.json')
def start(goal):
    os.makedirs(R, exist_ok=True)
    if other(): sys.exit('別のマシンが同じ枠で対戦中です。始めません')
    if alive(): return print('もう動いています')
    if os.path.exists(f'{R}/stop'): os.remove(f'{R}/stop')
    open(f'{R}/goal', 'w').write(str(goal))
    subprocess.Popen([sys.executable, os.path.abspath(__file__), 'loop', str(goal)], stdout=open(f'{R}/loop.log', 'a'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    print(now(), '始めました')
def copy():
    os.makedirs(OUT, exist_ok=True)
    for f in ('log', 'ratings'): os.path.exists(f'{R}/{f}') and shutil.copyfile(f'{R}/{f}', f'{OUT}/{f}')
    if os.path.isdir(f'{R}/states'):
        with tarfile.open('/tmp/states.tar.gz', 'w:gz') as t: t.add(f'{R}/states', 'states')
        shutil.copyfile('/tmp/states.tar.gz', f'{OUT}/states.tar.gz')
CN = dict(zip(range(1, 8), 'エルフ ロイヤル ウィッチ ドラゴン ナイトメア ビショップ ネメシス'.split()))
def stats():
    t, d = text(), done(); S = {g: (int(s), int(r)) for g, s, r in re.findall(r'対局開始 game=(\S+) seat=(\d) 相手=.*\((\d+)\)', t)}
    w = sum(o == 'win' for o in d.values()); seat = [[0, 0], [0, 0]]; cls = collections.defaultdict(lambda: [0, 0])
    for g, o in d.items():
        l = o != 'win'
        if g in S: seat[S[g][0]][l] += 1
        try:
            s = json.loads(open(f'{R}/states/{g}.jsonl').readline()); c = collections.Counter(x['cardId'] // 10000 % 10 for x in s['battle']['second' if s['yourSeat'] == 0 else 'first']['initialDeck']); c.pop(0, None); cls[CN[c.most_common(1)[0][0]]][l] += 1
        except (OSError, ValueError, KeyError, IndexError): cls['不明'][l] += 1
    rr = [S[g][1] for g in d if g in S]; est = ''
    if 0 < w < len(d) and rr:
        lo, hi = 1000, 2400
        for _ in range(50):
            m = (lo + hi) / 2; lo, hi = (m, hi) if sum(1 / (1 + 10 ** ((r - m) / 400)) for r in rr) < w else (lo, m)
        i = sum((p := 1 / (1 + 10 ** ((r - lo) / 400))) * (1 - p) for r in rr) * (math.log(10) / 400) ** 2; est = f'推定レート {lo:.0f}±{i ** -.5:.0f}、相手の平均 {sum(rr) / len(rr):.0f}'
    R_ = re.findall(r'rating=(\d+)', open(f'{R}/ratings').read()) if os.path.exists(f'{R}/ratings') else []
    print(now(), f'{len(d)}戦 {w}勝{len(d) - w}敗、先攻 {seat[0][0]}-{seat[0][1]}、後攻 {seat[1][0]}-{seat[1][1]}、レート {" ".join(R_[:1] + ["…"] + R_[-5:])}、{est}')
    print('相手のクラス別:', '、'.join(f'{c} {a}-{b}' for c, (a, b) in sorted(cls.items(), key=lambda x: -sum(x[1]))))
    print('エラー', len(re.findall(r'API エラー(?!.*active_bot)|illegal_move|Exception|探索に失敗|対応なし', t)), '件')
def watch(mins):
    end = time.time() + 60 * mins; goal = int(open(f'{R}/goal').read())
    while time.time() < end and len(done()) < goal:
        if not alive() and not os.path.exists(f'{R}/stop'): start(goal)
        time.sleep(10)
    copy(); stats(); print('すべて終わりました' if len(done()) >= goal else 'まだ続いています')
c, a = (sys.argv[1:2] or ['help'])[0], sys.argv[2:]
if c == 'setup': setup()
elif c == 'start': start(int(a[0]) if a else 40)
elif c == 'loop': loop(int(a[0]))
elif c == 'watch': watch(float(a[0]) if a else 9)
elif c == 'stats': stats()
elif c == 'stop': open(f'{R}/stop', 'w').close(); print('いまの試合が終わったら止まります')
else: print(__doc__)
