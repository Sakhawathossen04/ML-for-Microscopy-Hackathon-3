"""Rebuild the Phase 8 study. Use Python without -O. No training or test label inputs to inference."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,hashlib,sys,csv,zipfile,argparse
from PIL import Image
import numpy as np
from core8 import infer
from starter_replay import Replay
D=Path(__file__).resolve().parent
EXT=D/'external'
def read(p):
    with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def dump(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf8')
def sha(data):return hashlib.sha256(data).hexdigest()
def unpack(path):
    EXT.mkdir(exist_ok=True)
    with zipfile.ZipFile(path) as z:
        for f,sig in json.loads((D/'acquisitions.json').read_text()).items():
            name,=[k for k in z.namelist() if k.split('/')[-1]==Path(f).name]
            data=z.read(name)
            if sha(data)!=sig:raise ValueError(name)
            (D/f).write_bytes(data)
def cases(extra):
    data=[]
    for r in read(D/'results'/'predictions.csv'):
        area=int(r['pixels']);rate=float(r['cost'])/area
        data.append(dict(uid=r['uid'],domain=r['domain'],specimen=r['specimen'],roi=r['roi'],file_id=int(r['file_id']),
                         low=rate/1e6,high=(float(r['pair_cost'])/area-rate)/1e6))
        if r['domain']=='Nano':
            for tag in ('Top','Bottom'):data.append(dict(data[-1],uid=tag+'_'+r['roi'],domain=tag))
    if extra:
        from get20 import plan
        for t in plan():data.append(dict(t,uid='Voltage_'+t['roi'],domain='Voltage'))
    return data
def cohort(k):return dict(Left='Sides',Right='Sides',Top='Vertical',Bottom='Vertical').get(k,k)
def crop(t,reference=False):
    name=str(t['file_id'])+('_Mask.png' if reference else '.png')
    with Image.open(EXT/name) as im:
        x=(im.width-1024)//2;y=(im.height-1024)//2
        tag=t['domain']
        l,u,r,b=dict(Left=(x-464,y,x,y+1024),Right=(x+1024,y,x+1488,y+1024),
            Top=(x,y-320,x+1024,y),Bottom=(x,y+1024,x+1024,y+1344)).get(tag,(x,y,x+1024,y+1024))
        assert 0<=l<r<=im.width and 0<=u<b<=im.height
        raw=np.array(im.crop((l,u,r,b)).convert('RGB'))
    if reference:a=np.all(raw==[255,0,255],axis=2)
    else:
        assert np.array_equal(raw[:,:,0],raw[:,:,1]) and np.array_equal(raw[:,:,1],raw[:,:,2])
        a=raw[:,:,0]
    return np.ascontiguousarray(a.T if tag in ('Top','Bottom') else a)
def forecast(t):
    shape=(1024,dict(Sides=464,Vertical=320).get(cohort(t['domain']),1024))
    views={'bse_low':{'dwell_s':t['low']},'bse_high':{'dwell_s':t['high']}}
    def loader(_,key):
        if key!='bse_low':raise ValueError('unbudgeted view')
        return crop(t)
    reg=dict(roi='anonymous',views=views,crop_yxhw=[0,0,*shape])
    replay=Replay(reg,loader,budget=t['low']*1e6*np.prod(shape))
    a=replay.request('bse_low').image
    p,diag=infer(a)
    diag['low_estimate']=diag.pop('low');diag['high_estimate']=diag.pop('high')
    assert replay.requested==['bse_low'] and all(0<=v<=100 for v in p.values())
    return dict(**t,cohort=cohort(t['domain']),pixels=a.size,image_sha=sha(a.tobytes()),cost=float(replay.cost),
          pair_cost=(t['low']+t['high'])*1e6*a.size,**diag,**p),list(p)
def run(out,extra=True):
    if not __debug__:raise ValueError('Run without -O')
    out.mkdir(exist_ok=True,parents=True)
    for ledger in [json.loads((D/'locked8.json').read_text())['hashes'],json.loads((D/'acquisitions.json').read_text())]:
        for k,v in ledger.items():assert sha((D/k).read_bytes())==v,k
    if extra and (D/'voltage_sha.json').exists():
        for k,v in json.loads((D/'voltage_sha.json').read_text()).items():assert sha((EXT/k).read_bytes())==v,k
    records=cases(extra)
    assert len(records)==len({t['uid'] for t in records})==(84 if extra else 72)
    with ThreadPoolExecutor(4) as pool: pairs=list(pool.map(forecast,records))
    preds=[x for x,_ in pairs];methods=pairs[0][1]
    assert len({x['image_sha'] for x in preds})==len(preds)
    write(out/'decisions.csv',preds)
    seal=sha((out/'decisions.csv').read_bytes());print('Sealed',seal,flush=True)
    prior={x['uid']:x for x in read(D/'results'/'scores.csv')}
    scores=[]
    for t in preds:
        m=crop(t,True);target=100*float(m.mean())
        if t['uid'] in prior:
            old=prior[t['uid']]
            assert t['image_sha']==old['sha256'] and sha(m.tobytes())==old['mask_sha']
            assert abs(t['phase7']-float(old['frozen']))<1e-6 and abs(target-float(old['target']))<1e-7
        if t['domain']=='Voltage':assert sha(m.tobytes())==prior['Nano_'+t['roi']]['mask_sha']
        olderr=abs(t['phase7']-target);err=abs(t['phase8']-target)
        scores.append(dict(**t,target=target,p7_err=olderr,p8_err=err,gain=olderr-err,
            old_wrong=int(olderr>5),wrong=int(err>5),mask_sha=sha(m.tobytes())))
    write(out/'scores.csv',scores)
    summary=[];fold=[];pairs=[]
    for group in dict.fromkeys(t['cohort'] for t in scores):
        sub=[t for t in scores if t['cohort']==group]
        def stats(rows,k):
            e=np.array([abs(t[k]-t['target']) for t in rows])
            return dict(n=len(rows),mae_pp=e.mean(),median_pp=np.median(e),worst_pp=e.max(),wrong=int((e>5).sum()),
                  accepted=len(rows),saving_pct=100*(1-sum(t['cost'] for t in rows)/sum(t['pair_cost'] for t in rows)))
        for k in methods:
            row=dict(cohort=group,method=k,**stats(sub,k))
            summary.append(row)
            if k in ('phase7','phase8'):
                print(group,k,row['n'],round(row['mae_pp'],5),row['wrong'],round(row['worst_pp'],4),flush=True)
                for g in sorted({r['specimen'] for r in sub}):
                    fold.append(dict(cohort=group,method=k,specimen=g,**stats([r for r in sub if r['specimen']==g],k)))
        pairs.append(dict(cohort=group,improved=sum(r['gain']>1e-7 for r in sub),worse=sum(r['gain']< -1e-7 for r in sub),
              rescued=sum(r['old_wrong'] and not r['wrong'] for r in sub),introduced=sum(r['wrong'] and not r['old_wrong'] for r in sub)))
    write(out/'comparison.csv',summary);write(out/'by_specimen.csv',fold);write(out/'paired.csv',pairs)
    assert sha((out/'decisions.csv').read_bytes())==seal
    dump(out/'audit8.json',dict(rows=len(preds),decision_sha=seal,prior_images_and_references_checked=len(prior),
       prior_reproduced=True,requested_views=['bse_low'],development='Nano, G4 and Sides were all inspected before model lock.',
       stress='Vertical and Voltage reuse specimens. They do not establish specimen generalization.',
       masks='Reference images used after inference. Hash checks cover binary contents before decoding.',
       policy='All acquired measurements accepted. Wrong if absolute error strictly above 5 pp.'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--zip',type=Path);p.add_argument('--out',type=Path,default=D/'rerun8')
    p.add_argument('--skip-voltage',action='store_true')
    a=p.parse_args()
    if a.zip:unpack(a.zip)
    run(a.out,not a.skip_voltage)
