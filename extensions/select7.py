"""Lock the entire matched 10 kV G4 set without inspecting labels or predictions."""
from fetch_archive import B,fetch,members,concurrent,hashlib,json
import csv,openpyxl
def select():
    members()
    workbook=fetch('Metadata_All_Samples.xlsx')
    it=iter(openpyxl.load_workbook(workbook,read_only=True,data_only=True).active.values)
    header=next(it)
    rows=[dict(zip(header,r)) for r in it if r[0]]
    dev=list(csv.DictReader((B/'selection.csv').open()))
    dev_ids={int(t['file_id']) for t in dev}
    plan=[]
    for t in sorted((t for t in dev if t['view']=='bse_low'),key=lambda t:t['roi']):
        def matched(r):
            return r['Voltage']==10000 and r['Detector']=='BSE' and r['SEM']=='Helios G4 PFIB CXe' and '_'.join(r[k] for k in ['Sample','Kind','Etching'])==t['roi']
        lo,=[r for r in rows if matched(r) and r['Dwell Time cat']=='low']
        hi,=[r for r in rows if matched(r) and r['Dwell Time cat']=='high']
        assert lo['File Name'] not in dev_ids
        plan.append(dict(roi=t['roi'],specimen=t['specimen'],g4=int(lo['File Name']),nano=int(t['file_id']),g4_low=lo['Dwell Time'],g4_high=hi['Dwell Time']))
    assert len(plan)==12 and len(set(x['g4'] for x in plan))==12
    plan=dict(plan=plan,metadata_sha=hashlib.sha256(workbook.read_bytes()).hexdigest(),design='All 10kV G4 BSE low centre crops, shared labels. NanoLab left/right noncentral 464x1024 strips processed independently with reflection padding to square, scored on real pixels only. Same physical fields, descriptive stress tests.')
    f=B/'plan.json'
    if f.exists():assert json.loads(f.read_text())==plan
    else:f.write_text(json.dumps(plan,indent=2))
    return plan['plan']
if __name__=='__main__':
    plan=select()
    names=[f"Images/{r[k]}.png" for k in ('g4','nano') for r in plan]+[f"Masks/{r[k]}_Mask.png" for k in ('nano','g4') for r in plan]
    print(names,flush=True)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        work=[pool.submit(fetch,n) for n in names]
        for w in work:w.result()
