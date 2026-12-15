"""Phase 3. Real HCCI low-dwell BSE only. Prediction and scoring are separated."""
from pathlib import Path
from io import BytesIO
import hashlib, zipfile, json, csv, argparse
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def smooth(x,sigma):
    radius=int(sigma*4+0.5)
    k=np.exp(-.5*(np.arange(-radius,radius+1,dtype=float)/sigma)**2)
    k/=k.sum()
    for axis in (0,1):
        a=np.swapaxes(x,axis,0)
        padded=np.pad(a,[(radius,radius),(0,0)],mode='symmetric')
        x=np.swapaxes(sum(w*padded[j:j+len(a)] for j,w in enumerate(k)).astype(np.float32),axis,0)
    return x

def closing(x,r):
    for op in (np.max,np.min):
        for axis in (0,1):
            pad=[(0,0),(0,0)]
            pad[axis]=(r,r)
            x=op(sliding_window_view(np.pad(x,pad,mode='symmetric'),2*r+1,axis=axis),axis=-1)
    return x

def threshold(x,lower,upper):
    a,b=np.percentile(x,[lower,upper])
    y=np.clip((x-a)/max(b-a,1e-6),0,1).astype(np.float32)
    h,edges=np.histogram(y,bins=128,range=(0,1))
    centers=.5*(edges[:-1]+edges[1:])
    prob=h/h.sum()
    p=prob.cumsum()
    total=(prob*centers).cumsum()
    merit=(total[-1]*p-total)**2/np.maximum(p*(1-p),1e-12)
    t=centers[np.argmax(merit)]
    return y-t

def gate(s,c,cut=20):
    # Fixed signed gap in percentage points, identical to the Phase 2 CSV replay.
    return s if 100*(s.mean()-c.mean())>cut else c

def predict(raw):
    assert raw.dtype==np.uint8 and raw.shape==(1024,1024)
    b=(raw.astype(np.float32)/255).reshape(256,4,256,4).mean(axis=(1,3))
    x=smooth(b,1.5)
    closed=closing(b,2)
    s=threshold(x,12,92)<0
    c=threshold(smooth(closed,1.5),3,97)<0
    hard=gate(s,c)
    # Test-time perturbations of smoothing, closing width and contrast clipping.
    members=[]
    for radius,sigma,clip in [(1,1,2),(2,1,3),(2,1.5,3),(2,2,3),(3,2,4)]:
        ds=threshold(smooth(b,sigma),12,92)
        dc=threshold(smooth(closed if radius==2 else closing(b,radius),sigma),clip,100-clip)
        for dt in (-.025,0,.025):
            members.append(gate(ds<dt,dc<dt))
    cube=np.stack(members)
    frac=100*cube.mean(axis=(1,2))
    prob=cube.mean(axis=0)
    # Suppress unstable pixels by shrinking predictions toward the reference expert.
    variance=4*prob*(1-prob)
    shrink=variance*hard+(1-variance)*prob
    # Outlier-resistant weights for member area estimates using the median and MAD.
    mad=np.median(abs(frac-np.median(frac)))
    w=1/(1+((frac-np.median(frac))/max(1.,1.4826*mad))**2)
    weighted=np.average(cube,axis=0,weights=w)
    # Spatial alternative. Contrast relative to a morphological background.
    bg=closing(x,16)
    contrast=threshold(x-bg,3,97)<0
    # If uncorrected segmentation fragments under a small intensity change,
    # use the local background estimate in the disputed areas.
    unstable=np.abs(threshold(smooth(closed,1.5),3,97))<.10
    spatial=np.where(unstable,contrast,hard)
    # Exploratory after error review. A smooth routing weight, no ROI identifiers.
    # At 15% of pixels near the threshold the spatial and global experts tie.
    # The continuous map estimates expected area. Also report a hard-mask vote.
    risk=float(unstable.mean())
    alpha=risk**4/(risk**4+.15**4)
    risk_prob=alpha*spatial.astype(float)+(1-alpha)*hard.astype(float)
    preds={'smooth':s,'closing':c,'gate20':hard,'mean_vote':prob>=.5,
           'mad_vote':weighted>=.5,'uncertainty_blend':shrink,
           'local_contrast':contrast,'spatial_hybrid':spatial,'risk_soft':risk_prob,'risk_vote':risk_prob>=.5}
    info=dict(gap_pp=100*(s.mean()-c.mean()),chosen='smooth' if hard is s else 'closing',
              member_sd_pp=frac.std(),pixel_disagreement_pct=100*variance.mean(),
              sensitivity_pct=100*unstable.mean(),spatial_weight=alpha)
    return preds,info,variance,b

def write_rows(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def measure(pred,ref):
    mask=(pred>=.5).repeat(4,0).repeat(4,1)
    return dict(prediction_pct=100*pred.mean(),iou=(mask&ref).sum()/(mask|ref).sum())

def evaluate(archive,out,prior):
    out.mkdir(parents=True,exist_ok=True)
    # Test all members but read only low BSE images into predict().
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None: raise ValueError('CRC failure')
        idx,=[n for n in z.namelist() if n.endswith('index.json')]
        prefix=idx[:-len('index.json')]
        manifest=json.loads(z.read(idx))
        regions=manifest['regions']
        assert not manifest['synthetic'] and len(regions)==len({r['roi'] for r in regions})==12
        assert len({r['specimen'] for r in regions})==3
        def load(path):
            return np.load(BytesIO(z.read(prefix+path)),allow_pickle=False)
        results={r['roi']:predict(load('images/'+r['roi']+'__bse_low.npy')) for r in regions}
        # Predictions are now frozen. Read labels, then check the previous run.
        refs={r['roi']:load('labels/'+r['roi']+'.npy').astype(bool) for r in regions}
        checks=(prior/'inputs.sha256').read_text().splitlines()
        assert len(checks)==25
        for line in checks:
            digest,path=line.split('  ')
            assert digest==hashlib.sha256(z.read(prefix+path)).hexdigest(),path
    with (prior/'per_roi.csv').open(newline='') as f:
        old={(r['roi'],r['model']):r for r in csv.DictReader(f)}
    rows=[]; trace=[]; maps={}
    for r in regions:
        roi=r['roi']; specimen=r['specimen'];ref=refs[roi]
        pred,info,unc,b=results[roi]
        truth=100*ref.mean()
        assert np.isclose(truth,float(old[roi,'seeded']['reference_pct']))
        for name in ['otsu','seeded']+list(pred):
            if name in pred:
                val=measure(pred[name],ref)
            else:
                val={key:float(old[roi,name][key]) for key in ['prediction_pct','iou']}
            err=val['prediction_pct']-truth
            rows.append(dict(roi=roi,specimen=specimen,method=name,reference_pct=truth,**val,
                             signed_pp=err,absolute_pp=abs(err),within5=int(abs(err)<=5)))
        old_s,old_c=[float(old[roi,m]['prediction_pct']) for m in ['smooth','closing']]
        expected=old_s if old_s-old_c>20 else old_c
        trace.append(dict(roi=roi,specimen=specimen,**info,prior_replay_pct=expected,
                          direct_pct=100*pred['gate20'].mean(),reference_pct=truth,
                          delta_pp=100*pred['gate20'].mean()-expected,
                          smooth_delta=100*pred['smooth'].mean()-old_s,
                          closing_delta=100*pred['closing'].mean()-old_c))
        for key in ['gate20','spatial_hybrid','risk_vote','mad_vote','risk_soft']:
            maps[roi+'__'+key]=pred[key].astype(np.float32 if key=='risk_soft' else np.uint8)
        maps[roi+'__uncertainty']=np.rint(255*unc).astype(np.uint8)
    np.savez_compressed(out/'maps.npz',**maps)
    def metrics(key,subset):
        d=[r for r in rows if r['method']==key and subset in ['all',r['specimen']]]
        e=np.array([r['absolute_pp'] for r in d])
        return dict(method=key,group=subset,n=len(d),mae_pp=e.mean(),rmse_pp=np.sqrt((e**2).mean()),
                    median_pp=np.median(e),worst_pp=e.max(),within5=int((e<=5).sum()),iou=np.mean([r['iou'] for r in d]))
    methods=list(dict.fromkeys(r['method'] for r in rows))
    ranks=sorted([metrics(m,'all') for m in methods],key=lambda r:r['mae_pp'])
    folds=[metrics(m,s) for m in methods for s in sorted({r['specimen'] for r in regions})]
    for name,data in [('summary',ranks),('per_roi',rows),('by_specimen',folds),('trace',trace)]:
        write_rows(out/(name+'.csv'),data)
    # Fixed sensitivity audit, no best threshold chosen here.
    sweep=[]
    for kind,grid in [('gap_pp',[5,10,15,20,25,30,35,40,45,50]),('ambiguous_pct',[5,8,10,12,15,18,20,22,25,30])]:
        for cut in grid:
            errs=[]
            for r,diag in zip(regions,trace):
                key=r['roi'];pred=results[key][0]
                m=gate(pred['smooth'],pred['closing'],cut) if kind=='gap_pp' else (pred['spatial_hybrid'] if diag['sensitivity_pct']>cut else pred['gate20'])
                errs.append(100*abs(m.mean()-refs[key].mean()))
            sweep.append(dict(rule=kind,cut=cut,mae_pp=np.mean(errs),worst_pp=max(errs),within5=sum(e<=5 for e in errs)))
    write_rows(out/'sensitivity.csv',sweep)
    print('Verified ZIP CRC and all 25 prior hashes.')
    print('Maximum absolute difference vs replay (pp)', max(abs(r['delta_pp']) for r in trace))
    for r in ranks:print(r['method'],round(r['mae_pp'],6),r['within5'],round(r['worst_pp'],3),round(r['iou'],4))
    return results,refs,ranks,trace,rows,folds

def figures(out,result):
    from PIL import Image,ImageDraw,ImageFont
    results,refs,ranks,trace,rows,folds=result
    def font(sz,b=False):
        for name in (('arialbd.ttf' if b else 'arial.ttf'),('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf')):
            try: return ImageFont.truetype(name,sz)
            except OSError: pass
        return ImageFont.load_default(size=sz)
    def label(x,y,t,sz=20,color='#18364b',bold=False,anchor='lm'):
        draw.text((x,y),str(t),font=font(sz,bold),fill=color,anchor=anchor)
    ink='#153549'; muted='#476174'; teal='#007866'; orange='#ad5728'; blue='#306995'
    im=Image.new('RGB',(1330,770),'white')
    draw=ImageDraw.Draw(im)
    label(48,48,'PHASE 3    /    CARBIDE AREA FRACTION',19,teal,True)
    label(48,105,'Measurement error on 12 real SEM regions',40,ink,True)
    label(48,157,'One low-dwell BSE image per region. Every method reports all 12 measurements. Lower MAE is better.',22,muted)
    selected=[('otsu','Starter Otsu',muted),('seeded','Phase 2 seeded',orange),('gate20','Phase 3 fixed gate',blue),
              ('spatial_hybrid','Spatial hybrid',teal),('risk_vote','Risk-gated hybrid*',teal)]
    for x,t in [(48,'METHOD'),(373,'MAE IN PERCENTAGE POINTS'),(960,'WITHIN 5'),(1100,'IoU'),(1200,'WORST')]:
        label(x,226,t,17,muted,True)
    draw.line((48,251,1275,251),'#c8d7de',2)
    for j,(key,title,color) in enumerate(selected):
        r=next(row for row in ranks if row['method']==key)
        y=300+76*j
        label(48,y,title,24,ink,True)
        end=373+31*r['mae_pp']
        draw.rounded_rectangle((373,y-16,end,y+16),radius=5,fill=color)
        label(max(end+12,516),y,f"{r['mae_pp']:.2f}",22,color,True)
        label(984,y,f"{r['within5']}/12",22)
        label(1089,y,f"{100*r['iou']:.1f}%",22)
        label(1203,y,f"{r['worst_pp']:.2f}",22)
    for y in range(259,644,11):
        if all(abs(y-(300+76*k))>24 for k in range(5)): draw.line((497,y,497,y+6),'#526273',2)
    label(497,661,'4 pp target',17,muted,True,'mm')
    label(48,718,'* Exploratory routing changed one of 12 predictions after error review. Three specimens only. No independent test set.',19,muted)
    im.save(out/'comparison.png',optimize=True)
    im=Image.new('RGB',(1310,873),'white')
    draw=ImageDraw.Draw(im)
    label(33,43,'Where the second gate changed the decision',34,ink,True)
    label(33,90,'White = carbide. In the right column, brighter pixels indicate more disagreement among 15 perturbations.',20,muted)
    for k,t in enumerate(['Low-dwell BSE','Expert mask','Fixed gate','Risk-gated hybrid','Vote disagreement']):
        label(35+k*251,150,t,20,ink,True)
    for j,roi in enumerate(['Q980_0h_WC_Overview_Nital','Q980_9h_AC_Overview_Vilella']):
        pred,info,unc,b=results[roi]
        ref=refs[roi]
        y=186+328*j
        for k,v in enumerate([b,ref,pred['gate20'],pred['risk_vote'],unc]):
            pic=Image.fromarray(np.rint(v.astype(float)*255).clip(0,255).astype('uint8'))
            im.paste(pic.resize((232,232),Image.Resampling.NEAREST),(35+251*k,y))
        label(35,y+256,roi.replace('_',' '),15,ink,True)
        label(286,y+256,f'{100*ref.mean():.2f}%',20,ink,True)
        for k,m in [(2,'gate20'),(3,'risk_vote')]:
            label(35+251*k,y+256,f'{100*pred[m].mean():.2f}%  |  {100*abs(pred[m].mean()-ref.mean()):.2f} pp',19,blue if k==2 else teal,True)
        label(1039,y+256,f"Vote SD {info['member_sd_pp']:.2f} pp",18,muted)
    label(33,836,'The two remaining errors above 5 pp. The routing rule uses near-threshold area, separate from vote disagreement.',19,muted)
    im.save(out/'cases.jpg',quality=86,optimize=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('--prior',type=Path,default=Path(__file__).resolve().parent/'prior')
    parser.add_argument('--out',type=Path,default=Path('results'))
    args=parser.parse_args()
    result=evaluate(args.archive,args.out,args.prior)
    figures(args.out,result)

