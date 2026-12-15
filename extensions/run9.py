"""End-to-end offline replay. A paid event is one voltage reacquisition or one shared centre."""
from features9 import *
from policy9 import decide,risks,learned
from collections import defaultdict
import argparse,csv
def num(t):
    result={}
    for k,v in t.items():
        try:result[k]=float(v) if k not in ['uid','domain','roi','specimen','route','file_id','image_sha'] else v
        except ValueError:result[k]=v
    return result
def display_features(t):
    return {k:t[k] for k in ['initial','density','ambiguity','spread','raw','coarse','em_gap','geom','median']}
def replay(out,holdout=False):
    prefix='new_' if holdout else ''
    frames=list(map(num,read(out/(prefix+'features.csv'))))
    refs=list(map(num,read(out/'features.csv')))
    by={(t['roi'],t['domain']):t for t in frames+([t for t in refs if t['domain']=='Nano'] if holdout else [])}
    ctx={t['uid']:num(t) for t in read(out/(prefix+'context.csv'))}
    # Only comparative supervised baselines use earlier outcomes, always excluding the whole test specimen.
    historic={t['uid']:float(t['target']) for t in read(D/'study'/'scores.csv')}
    records=[]
    source={};fixed_checks=0
    for vertical in [False,True]:
        group=('G4_bands' if holdout else 'TopBottom') if vertical else ('5kV' if holdout else '20kV')
        tags=('Top','Bottom') if vertical else (('LowV',) if holdout else ('Voltage',))
        rows=[t for t in frames if t['domain'] in tags]
        risk={}
        if not holdout:
            for t in rows:
                train=[a for a in rows if a['specimen']!=t['specimen']]
                assert len(train)==(16 if vertical else 8) and all(a['roi']!=t['roi'] for a in train)
                risk[t['uid']]=learned([display_features(a) for a in train],[abs(a['initial']-historic[a['uid']]) for a in train],display_features(t))
        methods=['Phase8','P8_recovery','Always','Phase9']
        if not holdout:methods+=['Logistic_LOSO','Kernel_LOSO','No_core_filter','Cautious','No_budget']+['Gate_'+str(i) for i in (60,70,80,90,100,110,120,130,150,200)]
        for roi in sorted({t['roi'] for t in rows}):
            case=[by[roi,tag] for tag in tags];xs=[display_features(t) for t in case]
            aux=by[roi,'G4' if holdout and vertical else 'Nano']
            source.update({t['uid']:t for t in case})
            base_price=lambda t:float(t['pixels'])*1e6*t['low']
            def run_one(method):
                spent=[]
                def acquire():
                    if spent:raise RuntimeError('Double acquisition')
                    spent.append(base_price(aux))
                    if vertical:return [ctx[t['uid']] for t in case]
                    return [display_features(aux)]
                threshold=1.;override=None;head='robust'
                if method=='Phase8':override=[0.]*len(xs)
                elif method=='P8_recovery':
                    if vertical:override=[1.]*2;head='fixed'
                    else:override=[float(x['ambiguity']>10) for x in xs]
                elif method=='Always':override=[1.]*len(xs)
                elif method in ['Logistic_LOSO','Kernel_LOSO']:
                    override=[risk[t['uid']][int(method=='Kernel_LOSO')] for t in case];threshold=.5
                elif method=='No_core_filter':head='median'
                elif method=='Cautious':threshold=.8
                elif method.startswith('Gate_'):threshold=int(method[5:])/100
                decisions=decide(xs,vertical,acquire,threshold,override,head,method!='No_budget')
                get=int(bool(spent))
                assert get==int(any(r['request'] for r in decisions) and method!='No_budget')
                for j,(t,a) in enumerate(zip(case,decisions)):
                    records.append(dict(group=group,method=method,uid=t['uid'],specimen=t['specimen'],roi=roi,view=t['file_id'],
                        initial=t['initial'],risk=a['risk'],threshold=threshold,trigger=a['request'],action=a['action'],pred=a['pred'],
                        extra_file=aux['file_id'] if get else '',extra_scans=get if j==0 else 0,
                        initial_cost=base_price(t),extra_share=sum(spent)/len(case),cost=base_price(t)+sum(spent)/len(case),
                        pair_cost=base_price(t)+t['high']*1e6*t['pixels']))
            for method in methods:run_one(method)
    path=out/(prefix+'trace.csv');write(path,records);sig=sha(path.read_bytes())
    print(prefix+'sealed',sig,flush=True)
    targets={};hashes={}
    for uid,t in source.items():
        mask=crop(t,True);targets[uid]=100*float(mask.mean());hashes[uid]=sha(mask.tobytes())
        if not holdout:assert abs(targets[uid]-historic[uid])<1.e-7
        elif t['domain']=='LowV':assert abs(targets[uid]-historic['Nano_'+t['roi']])<1.e-7
    assert sig==sha(path.read_bytes())
    buckets=defaultdict(list)
    for r in records:
        y=targets[r['uid']];err=None if r['pred'] is None else abs(r['pred']-y)
        r.update(target=y,initial_error=abs(r['initial']-y),error=err,wrong=int(err is not None and err>5))
        buckets[r['group'],r['method']].append(r)
    write(out/(prefix+'scored.csv'),records)
    write(out/(prefix+'primary.csv'),[r for r in records if r['method']=='Phase9'])
    totals=[];folds=[]
    def summarize(k,m,rs):
        e=[t['error'] for t in rs if t['error'] is not None]
        bad=np.array([t['initial_error']>5 for t in rs]);score=np.array([t['risk'] for t in rs])
        pairs=score[bad,None]-score[None,~bad];auc=float(np.mean((pairs>0)+.5*(pairs==0))) if pairs.size else ''
        return dict(group=k,method=m,n=len(rs),accepted=len(e),coverage=len(e)/len(rs),mae=np.mean(e) if e else '',
                    worst=max(e) if e else '',wrong=sum(t['wrong'] for t in rs),triggered=sum(t['trigger'] for t in rs),
                    scans=sum(t['extra_scans'] for t in rs),saving=100*(1-sum(t['cost'] for t in rs)/sum(t['pair_cost'] for t in rs)),
                    caught=sum(t['trigger'] for t in rs if t['initial_error']>5),false_alarm=sum(t['trigger'] for t in rs if t['initial_error']<=5),
                    initial_failures=int(bad.sum()),auc=auc)
    for (k,m),b in buckets.items():
        a=summarize(k,m,b);totals.append(a)
        if not m.startswith('Gate_'):print(k,m,round(a['mae'],4) if a['mae']!='' else '-',a['wrong'],a['scans'],round(a['saving'],3),a['caught'],a['false_alarm'])
        if m=='Phase9':
            for g in sorted({r['specimen'] for r in b}):folds.append(dict(specimen=g,**summarize(k,m,[t for t in b if t['specimen']==g])))
    write(out/(prefix+'summary.csv'),totals);write(out/(prefix+'specimens.csv'),folds)
    dump(out/(prefix+'audit.json'),dict(decision_sha256=sig,mask_hashes=hashes,development=not holdout,
       shared_geometry=True,threshold_pp=5,stop_on_equality=True,comparison='Only logistic and kernel baselines train using previous outcomes from the two other specimens.'))
def start(out,extra=False):
    assert __debug__
    out.mkdir(exist_ok=True,parents=True)
    for k,h in json.loads((D/'freeze9.json').read_text())['sha256'].items():
        if sha((D/k).read_bytes())!=h:raise ValueError(k)
    for manifest in ['acquisitions.json','voltage_sha.json']+(['extra_sha.json'] if extra else []):
        for f,s in json.loads((D/manifest).read_text()).items():
            if sha((EXT/Path(f).name).read_bytes())!=s:raise ValueError(f)
    primary(out);replay(out)
    if extra:
        from features9 import extra as getextra
        getextra(out);replay(out,True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=D/'rerun9');p.add_argument('--extra',action='store_true')
    args=p.parse_args();start(args.out,args.extra)
