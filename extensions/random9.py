"""Compare against randomly assigned purchases matched in dwell, scan count and swaps."""
from pathlib import Path
import numpy as np,csv,sys
from run8 import read,write
def compare(out,new=False):
    prefix='new_' if new else ''
    rs=read(out/(prefix+'scored.csv'))
    summary=[];rng=np.random.default_rng(31909)
    draws=5000
    for group in sorted({t['group'] for t in rs}):
        active=[r for r in rs if r['method']=='Phase9' and r['group']==group]
        alt={r['uid']:float(r['pred']) for r in rs if r['method']=='Always' and r['group']==group}
        pairs=[[r for r in active if r['roi']==roi] for roi in sorted({r['roi'] for r in active})]
        masks=np.array([[int(t['trigger']) for t in p] for p in pairs])
        orig=np.array([[float(t['initial_error']) for t in p] for p in pairs])
        res=np.array([[abs(alt[t['uid']]-float(t['target'])) for t in p] for p in pairs])
        idx=np.tile(np.arange(len(pairs)),(draws,1))
        charges=[round(float(p[0]['initial_cost']),5) for p in pairs]
        for fee in sorted(set(charges)):
            columns=np.where(np.array(charges)==fee)[0]
            idx[:,columns]=columns[np.argsort(rng.random((draws,len(columns))),1)]
        random_masks=masks[idx]
        flip=rng.random((draws,len(pairs)))<.5
        random_masks[flip]=random_masks[flip,::-1]
        assert np.all(random_masks.any(2).sum(1)==masks.any(1).sum())
        assert np.all(random_masks.sum((1,2))==masks.sum())
        errors=np.where(random_masks,res,orig)
        mae=errors.mean((1,2));wrong=(errors>5).sum((1,2))
        summary.append(dict(group=group,draws=draws,extra=int(masks.any(1).sum()),switched=int(masks.sum()),
                mean_mae=mae.mean(),mean_wrong=wrong.mean(),q05_mae=np.quantile(mae,.05),q95_mae=np.quantile(mae,.95),
                zero_wrong_rate=np.mean(wrong==0),joint_rate=np.mean((wrong==0)&(mae<2))))
    write(out/(prefix+'random.csv'),summary);print(summary)
if __name__=='__main__':
    out=Path(sys.argv[1]);compare(out)
    if (out/'new_scored.csv').exists():compare(out,True)
