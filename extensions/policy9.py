"""Phase 9. No file names, labels, sample identities or test outcomes in primary routing."""
import numpy as np
TOL=5.
def risks(x,vertical):
    """Dimensionless risk indices, not calibrated probabilities."""
    delta=abs(x['raw']-x['coarse'])
    instability=delta/(2*TOL)
    if vertical:
        return max(x['density']/.30, x['ambiguity']/12., x['spread']/TOL)
    return max(instability,x['ambiguity']/15.)
def robust_area(z):
    # Suppress isolated dark texture only if there is no coherent core.
    if z['tone_area']<15 and z['support']<.5:
        return float(np.median([z['deep'],z['support'],z['smooth_area']]))
    # A robust multi-radius transfer with small allowance for partially occupied regions.
    vals=[z[f'r{r}s{s}'] for r in (0,1,2) for s in ('1.5','3')]
    area=float(np.median(vals))
    if area<15 and z['support']>=.5:
        area+=min(1.0,max(0.,z['material']-area)*.2)
    return area
def decide(xs,vertical,buy,threshold=1.,scores=None,head='robust',budget=True):
    """One voltage ROI or a pair of bands. buy() is lazy and is called at most once.
    On a missing view or exhausted budget, flag the at-risk measurements for review.
    """
    if len(xs)!=(2 if vertical else 1):raise ValueError('Incorrect group')
    if scores is None:scores=[risks(x,vertical) for x in xs]
    if len(scores)!=len(xs):raise ValueError('Missing risk')
    flags=[s>=threshold for s in scores]
    result=[dict(risk=float(s),request=int(a),action='STOP',pred=x['initial']) for s,a,x in zip(scores,flags,xs)]
    if not any(flags):return result
    evidence=buy() if budget else None
    for i,(flag,res) in enumerate(zip(flags,result)):
        if not flag:continue
        if not evidence:
            res.update(action='REVIEW',pred=None)
            continue
        if vertical:
            z=evidence[i]
            if head=='fixed':est=z['r2s3']
            elif head=='median':est=float(np.median([z[f'r{r}s{s}'] for r in (0,1,2) for s in ('1.5','3')]))
            else:est=robust_area(z)
        else:est=evidence[0]['initial']
        if np.isfinite(est) and 0<=est<=100:res.update(action='RESCAN_STOP',pred=float(est))
        else:res.update(action='REVIEW',pred=None)
    return result

def vector(r):
    return np.array([r['ambiguity']/10,r['density']/.2,r['spread']/5,
          abs(r['raw']-r['coarse'])/10,r['em_gap']/10,abs(r['geom']-r['median'])/10])
def learned(train,errors,test):
    """Regularized logistic and kernel-smoothed event risks. Train on two other specimens."""
    X=np.stack([vector(r) for r in train]);Y=np.array(errors)>TOL
    v=vector(test);sd=X.std(0).clip(.25);mu=X.mean(0)
    x=(X-mu)/sd;q=(v-mu)/sd
    w=np.exp(-.5*((x-q)**2).mean(1))
    kernel=(w@Y+.5)/(w.sum()+1.)
    design=np.c_[np.ones(len(X)),x];beta=np.zeros(design.shape[1])
    reg=np.diag([.3]+[2.]*x.shape[1])
    for _ in range(15):
        p=1/(1+np.exp(-np.clip(design@beta,-30,30)))
        step=np.linalg.solve((design.T*(p*(1-p)))@design+reg,design.T@(p-Y)+reg@beta)
        beta-=step
        if np.linalg.norm(step)<1.e-9:break
    lr=1/(1+np.exp(-np.clip(np.r_[1.,q]@beta,-30,30)))
    return float(lr),float(kernel)

