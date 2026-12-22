# swap.py ログ 局数 前のログ : 対局が終わった瞬間に今の対局プログラムを止め、書き換えた設定で続きを始める
import re,subprocess as s,sys,time,os,signal
l,n,p=sys.argv[1:4]; L=f'/home/user/runs/{l}.log'
pg=lambda q:[int(x) for x in s.run(['pgrep','-f',q],capture_output=True,text=True).stdout.split() if int(x)!=os.getpid()]
b=pg(f'blk.sh {l} '); d=pg('swbai.dll play'); assert len(d)==1,d
for x in b: os.kill(x,signal.SIGKILL)
c=lambda: len(re.findall(r'^\S+ \[\d+/\d+\] ',open(L,errors='ignore').read(),re.M)); k=c()
while c()==k and pg('swbai.dll play')==d: time.sleep(.03)
try: os.kill(d[0],signal.SIGKILL)
except ProcessLookupError: pass
print('止めた',time.strftime('%T'),c(),flush=True); time.sleep(2)
s.Popen(['/home/user/tools/blk.sh',l,n,p],stdout=s.DEVNULL,stderr=s.DEVNULL,stdin=s.DEVNULL,start_new_session=True)
