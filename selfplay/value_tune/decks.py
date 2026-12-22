from diag import *
sys_=__import__('sys'); sys_.path.insert(0,'/home/user/swb-ai/selfplay'); import search_duel as sd
O=collections.Counter(sd.expand(sd.NIGHTMARE)); N={}
R=collections.defaultdict(lambda:collections.defaultdict(list))
for f in glob.glob('/home/user/loop/pub/*.gz')+glob.glob('/home/user/loop/games/*.gz'):
    d=json.load(gzip.open(f,'rt')); m=d['_meta']; u=d['_us']; a=m['firstAgentId' if u==0 else 'secondAgentId']; o=m['secondAgentId' if u==0 else 'firstAgentId']
    N[a]=(d['firstAgentName' if u==0 else 'secondAgentName'],d['firstAgentRating' if u==0 else 'secondAgentRating'])
    k=[str(x)[3] for x in C.get(o,[]) if str(x)[3]!='0']
    if k and a in C: c=CLS[collections.Counter(k).most_common(1)[0][0]]; w=m['winnerSeat']==u; R[a][c].append(w); R[a]['計'].append(w)
s=lambda v:f'{100*np.mean(v):.0f}%({len(v)})' if v else '-'
nm={}
for f in list(glob.glob('/home/user/loop/pub/*.gz'))[:900]:
    d=json.load(gzip.open(f,'rt'))
    for fr in d['replayFrames'][::4]:
        for h in ('firstHand','secondHand'):
            for c in fr[h] or []: nm[c['cardId']]=c['name']
rows=[]
for a in R:
    if len(R[a]['計'])<40: continue
    D=collections.Counter(C[a]); same=sum((D&O).values()); rows.append((np.mean(R[a]['計']),a,same))
for q,a,same in sorted(rows,reverse=True)[:22]: print(N[a][0][:26],N[a][1],'一致%d/40'%same,'計',s(R[a]['計']),'ウィッチ',s(R[a]['ウィッチ']),'ビショップ',s(R[a]['ビショップ']),'ネメシス',s(R[a]['ネメシス']))
for lab,t in (('一致38以上',lambda x:x>=38),('30-37',lambda x:30<=x<38),('30未満',lambda x:x<30)):
    A=[a for q,a,x in rows if t(x) and not N[a][0].startswith('swbai')]; print(lab,len(A),'体',*[c+s(sum((R[a][c] for a in A),[])) for c in ('計','ウィッチ','ビショップ','ネメシス')])
for q,a,same in sorted(rows,reverse=True)[:5]:
    D=collections.Counter(C[a]); print(N[a][0],'こちらに無い:',{nm.get(k,k):v for k,v in (D-O).items()},'| 抜けている:',{nm.get(k,k):v for k,v in (O-D).items()})
