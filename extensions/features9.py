from run8 import D,EXT,read,write,cases,crop,forecast,sha,dump
from core8 import infer
from phase3 import smooth,closing
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from pathlib import Path
import json,sys
def context(a,b,c,centre):
    """Top, centre and bottom BSE pixel arrays. Only one extra centre for the two bands."""
    f=np.concatenate([a.T,b,c.T]).astype('f').reshape(416,4,256,4).mean((1,3))
    results=[{},{}]
    for r in (0,1,2):
        h=closing(f,r) if r else f
        for sigma in (1.5,3.,5.,7.):
            z=smooth(h,sigma)
            q=np.percentile(z[80:-80],centre)
            for j,w in enumerate((z[:80],z[-80:])):
                results[j][f'r{r}s{sigma:g}']=float(100*(w<q).mean())
    return results
def extract(t):
    roi=t['roi'];n=t['domain']
    a=crop(t)
    p,h=infer(a)
    return dict(**t,image_sha=sha(a.tobytes()),pixels=a.size,initial=p['phase8'],**{k:v for k,v in h.items() if k not in ['low','high','action','requests']},tail=h['low'],upper=h['high'],global_otsu=p['global_otsu'],median=p['median'],geom=p['geometry'])
def details(a,b,c,frac):
    f=np.concatenate([a.T,b,c.T]).astype('f').reshape(416,4,256,4)
    x=f.mean((1,3));dev=f.std((1,3))
    z=smooth(x,3)
    texture=smooth(dev,3)
    mid=z[80:-80];q=np.percentile(mid,frac);fg=mid<q
    tx=texture[80:-80]
    dark=np.median(mid[fg]);bright=np.median(mid[~fg])
    cutoff=np.median(tx[fg])*.5+np.median(tx[~fg])*.5
    guide=(texture-cutoff)*np.sign(np.median(tx[~fg])-np.median(tx[fg]))<0
    core=smooth((z<q).astype('f'),6)
    res=[]
    for sl in (np.s_[:80],np.s_[-80:]):
        mask=z[sl]<q
        res.append(dict(tone_area=100*mask.mean(),deep=100*(z[sl]<q-.3*(q-dark)).mean(),
          support=100*(mask & (core[sl]>.70)).mean(),smooth_area=100*(mask & guide[sl]).mean(),
          material=100*guide[sl].mean(),ratio=float(np.median(tx[fg])/np.median(tx[~fg])),
          tdiff=float((np.median(tx[~fg])-np.median(tx[fg]))/np.std(tx))))
    return res
def grouped(frames,central='Nano'):
    by={(t['roi'],t['domain']):t for t in frames}
    def go(roi):
        t=by[roi,'Top'];c=by[roi,central];b=by[roi,'Bottom']
        args=(crop(t),crop(c),crop(b),c['initial'])
        top,bot=context(*args)
        detail=details(*args)
        top.update(detail[0]);bot.update(detail[1])
        return [dict(uid=t['uid'],**top),dict(uid=b['uid'],**bot)]
    with ThreadPoolExecutor(4) as pool:return [r for pair in pool.map(go,sorted({t['roi'] for t in frames})) for r in pair]
def primary(out):
    pool_cases=[t for t in cases(True) if t['domain'] in ['Nano','Voltage','Top','Bottom']]
    with ThreadPoolExecutor(4) as pool:frames=list(pool.map(extract,pool_cases))
    old={t['uid']:t for t in read(D/'study'/'decisions.csv')}
    for r in frames:
        assert old[r['uid']]['image_sha']==r['image_sha'] and abs(float(old[r['uid']]['phase8'])-r['initial'])<1e-7
    write(out/'features.csv',frames)
    ctx=grouped(frames)
    write(out/'context.csv',ctx)
    print(len(frames),'phase 8 numerical matches',len(ctx),'context estimates')
def extra(out):
    from get5 import plan
    base=[r for r in cases(False) if r['domain']=='G4']
    new=[dict(t,uid='LowV_'+t['roi'],domain='LowV') for t in plan()]
    for t in base:
        new.extend([dict(t,uid=tag+'_'+t['roi'],domain=tag) for tag in ('G4','Top','Bottom')])
    with ThreadPoolExecutor(4) as pool:frames=list(pool.map(extract,new))
    write(out/'new_features.csv',frames)
    ctx=grouped([t for t in frames if t['domain']!='LowV'],'G4')
    write(out/'new_context.csv',ctx)
if __name__=='__main__':
    out=D/'bench9';out.mkdir(exist_ok=True);primary(out)
