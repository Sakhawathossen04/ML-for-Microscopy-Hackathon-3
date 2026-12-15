"""On-demand replay. Read only requested scans and no masks until all actions are recorded."""
from features9 import *
from policy9 import decide
import openpyxl
from collections import defaultdict
def check(out,new=False):
    prefix='new_' if new else ''
    trace=out/(prefix+'trace.csv')
    assert sha(trace.read_bytes())==json.loads((out/(prefix+'audit.json')).read_text())['decision_sha256']
    history=[t for t in read(trace) if t['method']=='Phase9']
    assert len({t['uid'] for t in history})==len(history)==36
    workbook=openpyxl.load_workbook(EXT/'Metadata_All_Samples.xlsx',read_only=True,data_only=True)
    it=iter(workbook.active.values);header=next(it);book={int(v[0]):dict(zip(header,v)) for v in it if v[0]}
    def meta(roi,voltage,sem,level='low'):
        r,=[v for v in book.values() if v['SEM']==sem and v['Voltage']==voltage and v['Detector']=='BSE' and v['Dwell Time cat']==level and '_'.join(v[k] for k in ('Sample','Kind','Etching'))==roi]
        return dict(roi=roi,file_id=int(r['File Name']),dwell=float(r['Dwell Time']))
    def same(a,b):assert abs(float(a)-float(b))<1.e-6,(a,b)
    grouped=defaultdict(list)
    for r in history:grouped[r['group'],r['roi']].append(r)
    def one(entry):
        (group,roi),rs=entry
        vert=group in ('TopBottom','G4_bands')
        inst='Helios G4 PFIB CXe' if group=='G4_bands' else 'Helios NanoLab'
        kv=10000 if vert else (5000 if new else 20000)
        low=meta(roi,kv,inst);hi=meta(roi,kv,inst,'high')
        tags=('Top','Bottom') if vert else ('Centre',)
        assert len(rs)==len(tags)
        events=[]
        def get(t,tag):
            v=crop(dict(t,domain=tag))
            events.append((t['file_id'],v.size*t['dwell']*1e6))
            return v
        def initial(v):
            p,h=infer(v)
            return dict(initial=p['phase8'],**h)
        raws=[get(low,tag) for tag in tags]
        xs=[initial(a) for a in raws]
        def buy():
            c=get(meta(roi,10000,inst),'Centre')
            estimate=initial(c)
            if not vert:return [estimate]
            args=(raws[0],c,raws[1],estimate['initial'])
            return [{**a,**b} for a,b in zip(context(*args),details(*args))]
        results=decide(xs,vert,buy)
        # Denied acquisition must trigger review without loading the scan.
        fallback=decide(xs,vert,lambda: (_ for _ in ()).throw(ValueError('Forbidden')),budget=False)
        assert len(events)==len(tags)+sum(int(r['extra_scans']) for r in rs)
        assert len(events)<=len(tags)+1
        same(sum(v for k,v in events),sum(float(r['cost']) for r in rs))
        for i,(r,z) in enumerate(zip(rs,results)):
            same(low['file_id'],r['view']);same(z['pred'],r['pred']);same(z['risk'],r['risk']);same(xs[i]['initial'],r['initial'])
            same((low['dwell']+hi['dwell'])*1e6*raws[i].size,r['pair_cost'])
            assert z['action']==r['action'] and (fallback[i]['action']=='REVIEW')==bool(z['request'])
            if r['extra_file']:same(r['extra_file'],events[-1][0])
        return dict(group=group,roi=roi,requests=len(events),files='|'.join(str(a) for a,b in events),cost=sum(b for a,b in events))
    with ThreadPoolExecutor(4) as pool:events=list(pool.map(one,grouped.items()))
    write(out/(prefix+'on_demand.csv'),events)
    # Independent reference extraction.
    targets={}
    from PIL import Image
    for r in history:
        with Image.open(EXT/(r['view']+'_Mask.png')) as im:
            x=(im.width-1024)//2;y=(im.height-1024)//2
            a,b={'Top':(y-320,y),'Bottom':(y+1024,y+1344)}.get(r['uid'].split('_')[0],(y,y+1024))
            pix=np.asarray(im.convert('RGB'))[a:b,x:x+1024]
            targets[r['uid']]=100*np.count_nonzero((pix[...,0]==255)&(pix[...,1]==0)&(pix[...,2]==255))/(pix.shape[0]*pix.shape[1])
    full=read(trace)
    for r in read(out/(prefix+'summary.csv')):
        sub=[t for t in full if t['group']==r['group'] and t['method']==r['method']]
        errors=[abs(float(t['pred'])-targets[t['uid']]) for t in sub if t['action']!='REVIEW']
        if errors:same(np.mean(errors),r['mae']);same(max(errors),r['worst'])
        same(sum(e>5 for e in errors),r['wrong']);same(len(errors),r['accepted'])
        same(100*(1-sum(float(t['cost']) for t in sub)/sum(float(t['pair_cost']) for t in sub)),r['saving'])
    result=dict(status='PASS',rows=len(history),on_demand_scans=sum(t['requests'] for t in events),replay_matches=True,
        budget_fallback=True,reference_recomputed=True,metadata_cost_checked=True)
    print(result)
    dump(out/(prefix+'verification.json'),result)
if __name__=='__main__':
    path=Path(sys.argv[1]);check(path)
    if (path/'new_trace.csv').exists():check(path,True)
