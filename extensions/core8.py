"""Frozen image-only inference. Inputs are one recorded low-dwell BSE crop."""
import numpy as np
from phase3 import smooth,closing,threshold
from phase6 import Experts,fraction

def unit(x):return float(np.clip(x,0,1))
def bounded(x):return float(np.clip(x,-4,4))

def infer(image):
    if image.dtype!=np.uint8 or image.ndim!=2:raise ValueError("Expected grayscale uint8")
    if image.shape[0]!=1024 or image.shape[1] not in (320,464,1024):raise ValueError("Unexpected dimensions")
    p=(1024-image.shape[1])//2
    e=Experts(np.pad(image,((0,0),(p,p)),mode='reflect'))
    sl=np.s_[:,p//4:256-p//4]
    area=lambda z:fraction(z[sl])
    local=np.array([area(z) for z in e.local.values()])
    g=area(e.g);f=area(e.candidates()['multiscale']);em=area(e.cm)
    a=float(e.u);s=float(local.std());d=float(e.edge)
    L=abs(g-local.mean());E=abs(em-g)
    dense=unit((d-.1)/.06)*unit((a-10)/3)
    w=unit((a-10)/4+unit((L-20)/10))
    # Dense, ambiguous textures are susceptible to foreground overestimation.
    # This is a directional area prior. It can fail on different material or contrast.
    m=f+w*(g-f)-dense*(L+unit((s-2)/1.5)*min(L,2*E))
    guarded=g if L>30 and s<1 and d<.12 else (g-L if a>12 and d>.14 else f)
    # Each additional estimate reprocesses existing pixels, without a new scan.
    block=image.astype('f').reshape(256,4,-1,4).mean(axis=(1,3))/255
    def global_area(r,sigma=1.5,q=5,offset=0):
        z=closing(block,r) if r else block
        return fraction(threshold(smooth(z,sigma),q,100-q)<offset)
    raw=global_area(0);fine=global_area(1);coarse=global_area(5)
    low=global_area(2,2.5,1,-.04);hi=global_area(2,2.5,12)
    flat=unit((g-raw-10)/15);fill=unit((g-50)/10)
    plate=g+bounded((1-fill)*(coarse-g)+fill*(hi-g))*.65
    blend=unit((g-coarse-1)/4)*unit((g-35)/5)
    bright=unit((em-g)/4)*unit((a-4)/3)
    texture=unit((fine-g-1)/3)*unit((coarse-g+3)/3)
    posterior=unit((6-a)/2)*unit((25-g)/5)
    unstable=unit((s-4)/3)
    bg=m+unit((m-g+16)/8)*.35*bounded(coarse-m)
    def combine(b,geometry=True,mixture=True):
        base=g+.5*blend*bounded(raw-g)*(1-b)+b*.7*bounded(low-g)
        base+=.65*texture*bounded(low-g)
        if mixture:base+=posterior*bounded(em-g)
        base=base*(1-flat)+flat*plate+unstable*bounded(raw-g)
        return base*(1-dense)+dense*bg if geometry else base
    weight=bright*unit(.5+(em-raw)/8)
    final=combine(weight)
    preds=dict(phase7=f,global_otsu=g,guarded=guarded,geometry=m,
        median=np.median([raw,fine,coarse,low,hi,g,em]),bounded_mix=combine(0),
        brightness_gate=combine(bright),no_dense=combine(weight,False),
        no_em_refine=combine(weight,True,False),phase8=final)
    preds={k:float(np.clip(v,0,100)) for k,v in preds.items()}
    route='dense correction' if dense>.5 else ('interior recovery' if flat>.5 else 'scale consensus')
    return preds,dict(route=route,ambiguity=a,density=d,spread=s,local_gap=L,em_gap=E,
        raw=raw,fine=fine,coarse=coarse,low=low,high=hi,posterior=em,dense=dense,flat=flat,
        weight=weight,delta=preds['phase8']-f,action='ACCEPT',requests=1)

