"""Phase 6: area-fraction recovery with a strict replay acquisition budget."""
from pathlib import Path
from io import BytesIO
from itertools import product,combinations
from functools import lru_cache
import argparse,csv,json,hashlib,zipfile
import numpy as np
from phase3 import smooth,closing,threshold,gate,write_rows
from starter_replay import Replay
HERE=Path(__file__).resolve().parent
LOW,HIGH,SE='bse_low','bse_high','se_low'
TOL=5.
PRIMARY='three_regime'
# The primary settings and one-at-a-time sensitivity analysis are fixed in advance of this run.
SETTINGS=(5.,15.,16,.5)
SWEEP={'stable_pct':[3.,4.,5.,6.,7.],'ambiguous_pct':[12.,15.,18.,20.],
       'background_radius':[12,16,20],'mixture_weight':[.25,.5,.75,1.]}
def variant_grid():
    for j,(name,values) in enumerate(SWEEP.items()):
        for v in values:
            settings=list(SETTINGS);settings[j]=v
            yield name,v,tuple(settings)

def mixture_posterior(x):
    """Weighted two-Gaussian EM on a 256-bin intensity histogram. Dark component is foreground."""
    a,b=np.percentile(x,[3,97])
    y=np.clip((x-a)/max(b-a,1.e-6),0,1)
    n,edges=np.histogram(y,bins=256,range=(0,1))
    pos=(edges[:-1]+edges[1:])*.5
    # Multiple deterministic starts reduce local optima. Choose by image likelihood only.
    def resp(values,mu,var,weight):
        score=np.log(weight)-.5*(np.log(var)+(values[...,None]-mu)**2/var)
        offset=score.max(axis=-1)
        exp=np.exp(score-offset[...,None]);den=exp.sum(axis=-1)
        return exp/den[...,None],offset+np.log(den)
    candidates=[]
    for initial in ([.2,.8],[.1,.6],[.4,.9]):
        mu=np.array(initial);var=np.full(2,.04);weight=np.full(2,.5)
        for _ in range(80):
            r,_=resp(pos,mu,var,weight)
            rk=n[:,None]*r
            mass=rk.sum(0).clip(min=.001)
            loc=(rk*pos[:,None]).sum(0)/mass
            var=(rk*(pos[:,None]-loc)**2).sum(0)/mass+.001
            weight=mass/mass.sum()
            diff=np.max(np.abs(mu-loc));mu=loc
            if diff<1.e-6:break
        _,ll=resp(pos,mu,var,weight)
        candidates.append((float(n@ll),mu,var,weight))
    _,mu,var,weight=max(candidates,key=lambda a:a[0])
    return resp(y,mu,var,weight)[0][:,:,mu.argmin()].astype(np.float32)

class Experts:
    """No image name, group identifier, label or previous result enters inference."""
    def __init__(self,raw):
        assert raw.dtype==np.uint8 and raw.shape==(1024,1024)
        block=(raw.astype(np.float32)/255).reshape(256,4,256,4).mean(axis=(1,3))
        self.x=smooth(block,1.5)
        self.c=smooth(closing(block,2),1.5)
        self.ds=threshold(self.x,12,92)
        self.dc=threshold(self.c,3,97)
        self.g=gate(self.ds<0,self.dc<0)
        self.band=abs(self.dc)<.1
        self.u=100.*self.band.mean()
        self.cm=mixture_posterior(self.c)
        self.local={r:threshold(self.x-closing(self.x,r),3,97)<0 for r in (12,16,20)}
        self.old=np.where(self.band,self.local[16],self.g) if self.u>15 else self.g
        self.edge=sum(np.count_nonzero(np.diff(self.g,axis=a)) for a in (0,1))/max(1,self.g.sum())
        self.map=self.route()
    def route(self,stable=5.,ambiguous=15.,radius=16,weight=.5):
        if self.u>ambiguous:return self.local[radius]
        if self.u<stable:
            # Reject a grossly inconsistent histogram fit. The cap is in area percentage points.
            if abs(self.cm.mean(dtype=float)-self.g.mean())>.05:return self.g
            return (1-weight)*self.g+weight*self.cm
        return self.g
    def reason(self):
        if self.u>15:return 'background correction'
        if self.u<5 and abs(self.cm.mean(dtype=float)-self.g.mean())<=.05:return 'posterior fusion'
        return 'global threshold'
    def candidates(self):
        local=np.mean([self.local[r] for r in (12,16,20)],axis=0)
        soft=np.clip((self.u-10)/10,0,1)
        confidence=np.clip((8-self.u)/5,0,1)
        avg=self.g+.5*confidence*(self.cm-self.g) if abs(self.cm.mean(dtype=float)-self.g.mean())<=.05 else self.g
        return {'phase3':self.old,'global':self.g,'em_only':self.cm,'local_only':self.local[16],
          'background_gate':self.route(0),'posterior_gate':self.route(5,101),
          'three_regime':self.map,'soft_gate':soft*local+(1-soft)*avg,
          'multiscale':local if self.u>15 else self.map,
          'posterior_hard':self.map>=.5,
          'mixture_full':self.route(weight=1.)}

def fraction(m):return 100*float(np.mean(m,dtype=float))
def features(e):
    return np.array([e.u/10,e.edge*5,fraction(e.g)/50,abs(fraction(e.cm)-fraction(e.g))/10,
             abs(fraction(e.local[16])-fraction(e.g))/10])
def se_correct(e,raw):
    # SE may reverse contrast. Learn its orientation from already acquired BSE interiors.
    block=(raw.astype(np.float32)/255).reshape(256,4,256,4).mean(axis=(1,3))
    obs=smooth(block,1.5)
    fg=e.map>=.5
    if not fg.any() or fg.all():return e.map
    diff=np.median(obs[fg])-np.median(obs[~fg])
    z=threshold(-obs if diff>0 else obs,3,97)
    s=(z<0)
    # Auxiliary detector can change only uncertain boundary pixels.
    rim=closing(fg.astype(float),1)-(-closing(-fg.astype(float),1))
    transition=(abs(e.dc)<.05)|(rim>0)
    return np.where(transition,.75*e.map+.25*s,e.map)
def overlap(m,truth):
    hard=(m>=.5).repeat(4,0).repeat(4,1)
    return float((hard&truth).sum()/max(1,(hard|truth).sum()))

class Data:
    def __init__(self,archive):
        self.z=zipfile.ZipFile(archive)
        idx,=[s for s in self.z.namelist() if s.endswith('index.json')]
        self.prefix=idx[:-10];manifest=json.loads(self.z.read(idx))
        assert not manifest['synthetic']
        self.regs=manifest['regions']
        assert len(self.regs)==len({r['roi'] for r in self.regs})==12
        self.full_cost=sum(self.fee(r,LOW)+self.fee(r,HIGH) for r in self.regs)
        self.initial_cost=sum(self.fee(r,LOW) for r in self.regs)
        self.cap=.15*self.full_cost
        self.memo={}
    def fee(self,r,v):return r['views'][v]['dwell_s']*1e6*np.prod(r['crop_yxhw'][-2:])
    @lru_cache(None)
    def image(self,id,v):return np.load(BytesIO(self.z.read(self.prefix+'images/'+id+'__'+v+'.npy')),allow_pickle=False)
    def start(self,r):
        return Replay(r,self.image)
    def analyse(self,stream,v):
        raw=stream.request(v).image
        digest=hashlib.sha256(raw.tobytes()).digest()
        if digest not in self.memo:self.memo[digest]=Experts(raw)
        return self.memo[digest]

def training_choice(training,y):
    """Choose a recovery head on training samples only, with a safety penalty."""
    choices=['three_regime','phase3','soft_gate','multiscale','mixture_full','background_gate']
    err=np.array([[abs(fraction(e.candidates()[k])-t) for k in choices] for e,t in zip(training,y)])
    loss=err+5*(err>TOL)
    idx=np.argmin(loss.mean(axis=0))
    X=np.stack([features(e) for e in training])
    def decide(test):
        z=(X-features(test))/np.maximum(X.std(0),.15)
        w=np.exp(-.5*np.mean(z*z,axis=1))+.1
        posterior=np.exp(-np.average(loss,axis=0,weights=w)/1.5)
        posterior/=posterior.sum()
        pool=test.candidates()
        mix=np.average([pool[k] for k in choices],axis=0,weights=posterior)
        return {'train_select':pool[choices[idx]],'kernel_stack':mix}
    return decide,choices[idx]

def baseline_and_recovery(data):
    # New, independent replay streams for every paid acquisition arm.
    initial=[data.start(r) for r in data.regs]
    experts=[data.analyse(p,LOW) for p in initial]
    answers={}; tags={}
    def record(name,maps,streams,notes):
        answers[name]=[(m,list(p.requested),float(p.cost),t) for m,p,t in zip(maps,streams,notes)]
    for k in experts[0].candidates():
        record(k,[e.candidates()[k] for e in experts],initial,[e.reason() if k==PRIMARY else k for e in experts])
    for param,value,setting in variant_grid():
        record('sweep_'+param+'_'+str(value),[e.route(*setting) for e in experts],initial,['sensitivity']*12)
    # The original low-view costs are always reserved first. Only take an extra
    # view if the complete run remains STRICTLY below 15% of reference cost.
    for policy in ('se_everywhere','se_uncertain','se_complex','one_high','se_then_high'):
        remaining=data.cap-data.initial_cost
        streams=[data.start(r) for r in data.regs]
        es=[data.analyse(p,LOW) for p in streams]
        masks=[e.map for e in es]; notes=['stop after initial BSE']*12
        if policy.startswith('se_'):
            for i,(e,p,r) in enumerate(zip(es,streams,data.regs)):
                take=policy=='se_everywhere' or e.u>15 or (policy in ('se_complex','se_then_high') and e.edge>.15)
                if take and data.fee(r,SE)<remaining:
                    masks[i]=se_correct(e,p.request(SE).image)
                    remaining-=data.fee(r,SE);notes[i]='bounded SE boundary update'
        if policy in ('one_high','se_then_high'):
            for i,(e,p,r) in enumerate(zip(es,streams,data.regs)):
                if e.u>15 and data.fee(r,HIGH)<remaining:
                    q=data.analyse(p,HIGH)
                    masks[i]=.5*masks[i]+.5*q.map
                    remaining-=data.fee(r,HIGH);notes[i]+=' / high BSE average'
        record(policy,masks,streams,notes)
    return experts,initial,answers

def run(archive,out):
    out.mkdir(exist_ok=True,parents=True)
    data=Data(archive)
    experts,initial,answers=baseline_and_recovery(data)
    regs=data.regs;groups=sorted(set(r['specimen'] for r in regs))
    assert len(groups)==3
    def ref(i):
        a=np.load(BytesIO(data.z.read(data.prefix+'labels/'+regs[i]['roi']+'.npy')),allow_pickle=False)
        assert a.shape==(1024,1024) and np.isin(a,[0,1]).all()
        return a.astype(bool)
    plans=[]
    for g in groups:
        train=[i for i,r in enumerate(regs) if r['specimen']!=g]
        test=[i for i,r in enumerate(regs) if r['specimen']==g]
        assert len(train)==8 and len(test)==4
        choose,head=training_choice([experts[i] for i in train],[fraction(ref(i)) for i in train])
        plans.append(dict(test_group=g,training='|'.join(sorted({regs[i]['specimen'] for i in train})),selected=head))
        for i in test:
            for method,m in choose(experts[i]).items():
                answers.setdefault(method,[None]*12)[i]=(m,[LOW],float(initial[i].cost),head if method=='train_select' else 'train kernel')
    # All policies have acted. Labels and archived outcomes are used for evaluation below.
    truth=[ref(i) for i in range(12)]
    assert data.z.testzip() is None
    for filename in ('inputs.sha256','phase5_views.sha256'):
        for line in (HERE/filename).read_text().splitlines():
            h,path=line.split('  ')
            assert hashlib.sha256(data.z.read(data.prefix+path)).hexdigest()==h
    with (HERE/'phase5_decisions.csv').open(newline='') as f:
        old={(r['method'],r['roi']):r for r in csv.DictReader(f)}
    previous=['low_only','gain_bse_high_fusion_3','cascade_boundary','phase4_review','all_bse_high_fusion','kernel_0.25']
    rows=[];stats=[];by_group=[];masks={};traces=[]
    for name in previous+list(answers):
        fold=[]
        for i,(e,r,t) in enumerate(zip(experts,regs,truth)):
            roi=r['roi'];y=fraction(t)
            if name in previous:
                prev=old[name,roi]
                assert y==float(prev['reference_pct'])
                views=prev['requested'].split(';');cost=float(prev['cost'])
                pred=float(prev['prediction_pct']);ok=prev['accepted']=='True';iou=None;reason='prior run'
            else:
                m,views,cost,reason=answers[name][i]
                assert m.shape==(256,256) and np.isfinite(m).all() and m.min()>=0 and m.max()<=1
                pred=fraction(m);ok=True
                iou=overlap(m,t) if not name.startswith('sweep_') else None
                if name=='phase3':assert abs(pred-float(old['low_only',roi]['prediction_pct']))<1e-7
                if name==PRIMARY:
                    masks[roi]=m.astype(np.float32)
                    traces.append(dict(roi=roi,specimen=r['specimen'],ambiguity_pct=e.u,edge_density=e.edge,
                        global_pct=fraction(e.g),local_pct=fraction(e.local[16]),em_pct=fraction(e.cm),route=reason,
                        reference_pct=y,prior_pct=fraction(e.old),prediction_pct=pred,old_error_pp=abs(fraction(e.old)-y),
                        new_error_pp=abs(pred-y),gain_pp=abs(fraction(e.old)-y)-abs(pred-y),iou=iou))
            assert views[0]==LOW and len(views)==len(set(views))
            assert abs(cost-sum(data.fee(r,v) for v in views))<1e-6
            err=abs(y-pred)
            fold.append(dict(method=name,specimen=r['specimen'],roi=roi,requested=';'.join(views),cost=cost,
                             accepted=ok,reference_pct=y,prediction_pct=pred,error_pp=err,wrong=int(ok and err>TOL),iou=iou,reason=reason))
        rows+=fold
        for g in groups:
            subset=[r for r in fold if r['specimen']==g];a=[r for r in subset if r['accepted']]
            by_group.append(dict(method=name,specimen=g,mae_pp=np.mean([r['error_pp'] for r in a]),accepted=len(a),
                                 wrong=sum(r['wrong'] for r in a),cost=sum(r['cost'] for r in subset)))
        accepted=[r for r in fold if r['accepted']]
        n=len(accepted);wrong=sum(r['wrong'] for r in fold);cost=sum(r['cost'] for r in fold)
        mae=float(np.mean([r['mae_pp'] for r in by_group[-3:]]))
        saving=100*(1-cost/data.full_cost)
        stats.append(dict(method=name,mae_pp=mae,worst_pp=max(r['error_pp'] for r in accepted),wrong_stops=wrong,
                 accepted=n,coverage=n/12,cost=cost,saving_pct=saving,relative_low=cost/data.initial_cost,
                 extra_scans=sum(r['requested'].count(';') for r in fold),wrong_all=wrong/12,wrong_accepted=wrong/n,
                 mean_iou=np.mean([r['iou'] for r in accepted]) if accepted[0]['iou'] is not None else None,
                 joint_pass=int(mae<2 and saving>85 and wrong==0 and n==12)))
    for fn,table in [('summary',[r for r in stats if not r['method'].startswith('sweep_')]),
                     ('sensitivity',[r for r in stats if r['method'].startswith('sweep_')]),
                     ('per_specimen',by_group),('decisions',rows),('trace',traces),('folds',plans)]:
        write_rows(out/(fn+'.csv'),table)
    np.savez_compressed(out/'primary_maps.npz',**masks)
    print('Reference cost',data.full_cost,'cap',data.cap,'initial',data.initial_cost)
    for s in stats:
        print(s['method'],*(round(s[k],5) for k in ('mae_pp','worst_pp','wrong_stops','saving_pct','joint_pass')))
    return data,experts,truth,stats,rows,traces,answers

def assess(out,result):
    data,experts,truth,stats,rows,traces,answers=result
    regs=data.regs
    # Same-budget diagnostic on held-out recordings, after policy decisions.
    # Randomize complete bundles within each specimen, never the estimator.
    import itertools
    @lru_cache(None)
    def counterfactual(i,views):
        r=regs[i];p=data.start(r)
        e=data.analyse(p,LOW);m=e.map
        if SE in views:m=se_correct(e,p.request(SE).image)
        if HIGH in views:m=.5*m+.5*data.analyse(p,HIGH).map
        return p.cost,abs(fraction(m)-fraction(truth[i]))
    random=[]
    for method in ('se_everywhere','se_uncertain','se_complex','one_high','se_then_high'):
        sets=[]
        for g in sorted({r['specimen'] for r in regs}):
            ix=[i for i,r in enumerate(regs) if r['specimen']==g]
            sequence=[tuple(answers[method][i][1]) for i in ix]
            budget=sum(answers[method][i][2] for i in ix)
            scores=[]
            for perm in sorted(set(itertools.permutations(sequence))):
                cost,err=zip(*(counterfactual(i,b) for i,b in zip(ix,perm)))
                if abs(sum(cost)-budget)<1e-6:scores.append(float(np.mean(err)))
            sets.append(scores)
        dist=np.array([np.mean(a) for a in product(*sets)])
        got=next(s['mae_pp'] for s in stats if s['method']==method)
        assert min(abs(dist-got))<1e-7
        random.append(dict(method=method,mae_pp=got,matched_mae=dist.mean(),placements=len(dist),
                           matched_min=dist.min(),matched_max=dist.max(),better=int((dist<got-1e-7).sum())))
    write_rows(out/'random_exact.csv',random)
    # Controlled perturbations, no new independent data.
    rng=np.random.default_rng(3196)
    probes={'original':lambda a:a,'flip':lambda a:a[:,::-1],
            'contrast_90':lambda a:np.clip(np.rint(128+.9*(a.astype(float)-128)),0,255).astype(np.uint8),
            'gaussian_sd2':lambda a:np.clip(np.rint(a+rng.normal(0,2,a.shape)),0,255).astype(np.uint8),
            'gamma_1.1':lambda a:np.rint(255*(a/255.)**1.1).astype(np.uint8)}
    stress=[]
    for k,f in probes.items():
        ex=experts if k=='original' else [Experts(f(data.image(r['roi'],LOW))) for r in regs]
        for name in ('phase3','three_regime','multiscale','soft_gate','mixture_full'):
            errors=[abs(fraction(e.candidates()[name])-fraction(t)) for e,t in zip(ex,truth)]
            stress.append(dict(probe=k,method=name,mae_pp=np.mean(errors),worst_pp=max(errors),
                        wrong_stops=sum(v>TOL for v in errors),routes_changed=sum(a.reason()!=b.reason() for a,b in zip(ex,experts))))
    write_rows(out/'robustness.csv',stress)
    # Hard and soft maps for independent checks and reuse.
    maps={}
    for r,e,t in zip(regs,experts,truth):
        for k in ('phase3','three_regime','multiscale'):
            maps[r['roi']+'__'+k]=e.candidates()[k].astype(np.float32)
    np.savez_compressed(out/'recovery_maps.npz',**maps)
    print('All optional policies within budget:',all(r['cost']<data.cap for r in stats if r['method'] in answers))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('archive',type=Path)
    ap.add_argument('--out',type=Path,default=Path('results'))
    args=ap.parse_args()
    result=run(args.archive,args.out)
    assess(args.out,result)
    result[0].z.close()

