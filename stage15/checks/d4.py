from seatduel import *
sc.load_bundle(str(HERE/'bundle.json')); rows=[d for d in json.load(open(HERE/'decks15.json'))['decks'] if d['kind']=='ranked']; v=torch.load('/root/work/g0.pt')[:sp.n_net]
t=time.time(); show(run(v,v,rows,12000,seed=9),'本番と同じ'); print(time.time()-t)
Arena.extra_pp_rule=lambda s:None
t=time.time(); show(run(v,v,rows,12000,seed=9),'いままで'); print(time.time()-t)
