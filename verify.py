"""Independent checks for the official crop benchmark and extension tables."""
import zipfile,io,json,sys,hashlib,csv
from pathlib import Path
import numpy as np
D=Path(__file__).parent
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def check(root):
    if not __debug__:raise RuntimeError("Do not use -O")
    with zipfile.ZipFile(D/'processed.zip') as z:
        assert z.testzip() is None
        meta=json.loads(z.read('processed/index.json'))
        regs={t['roi']:t for t in meta['regions']}
        y={k:np.load(io.BytesIO(z.read('processed/labels/'+k+'.npy')),allow_pickle=False).mean() for k in regs}
        assert len(y)==12 and len([k for k in z.namelist() if '/images/' in k and k.endswith('.npy')])==48
    summary=json.loads((root/'summary.json').read_text())
    assert hashlib.sha256((root/'decisions.csv').read_bytes()).hexdigest()==summary['decision_sha256']
    for f in json.loads((root/'folds.json').read_text()):
        assert len(f['test'])==4 and len(f['train'])==8 and not set(f['train'])&set(f['test'])
        assert all(regs[k]['specimen']!=f['held_out'] for k in f['train'])
    def same(a,b):assert np.isclose(float(a),float(b),atol=1e-8,rtol=1e-12),(a,b)
    rr=read(root/'roi_results.csv')
    assert len(rr)==len(read(root/'decisions.csv'))
    for r,d in zip(rr,read(root/'decisions.csv')):
        assert all(r[k]==v for k,v in d.items())
        k=r['roi'];v=r['requested'].split('>');assert v in [['bse_low'],['bse_low','bse_high'],['bse_low','se_low'],['bse_low','bse_high','se_low']]
        same(r['reference_fraction'],y[k]);same(r['error_pp'],100*abs(float(r['prediction_fraction'])-y[k]))
        same(r['cost_proxy'],sum(regs[k]['views'][tag]['dwell_s']*1e6*1024**2 for tag in v))
    for name,m in summary['policies'].items():
        case=[t for t in rr if t['policy']==name]
        assert set(t['roi'] for t in case)==set(regs) and len(case)==12
        acc=[r for r in case if int(r['accepted'])];same(len(acc)/12,m['coverage'])
        same(sum(float(t['error_pp'])>5 for t in acc),m['wrong'])
        if len(acc)==12:same(np.mean([float(t['error_pp']) for t in acc]),m['mae_pp'])
        same(sum(float(t['cost_proxy']) for t in case)/12,m['cost_proxy'])
    print("PASS: 48 crops, 12 references, 3 grouped folds,",len(rr),"policy decisions")
if __name__=='__main__':check(Path(sys.argv[1]) if len(sys.argv)>1 else D/'results')
