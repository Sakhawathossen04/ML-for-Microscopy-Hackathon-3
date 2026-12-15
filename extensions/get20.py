from fetch_archive import B,fetch,members,concurrent,hashlib,json
import openpyxl
def plan():
    wb=openpyxl.load_workbook(B/'external'/'Metadata_All_Samples.xlsx',read_only=True,data_only=True)
    it=iter(wb.active.values);head=next(it)
    rows=[dict(zip(head,t)) for t in it if t[0]]
    cohort=[]
    for r in json.loads((B/'plan.json').read_text())['plan']:
        lo,hi=[next(t for t in rows if t['SEM']=='Helios NanoLab' and t['Voltage']==20000 and t['Detector']=='BSE' and t['Dwell Time cat']==k and '_'.join(t[j] for j in ['Sample','Kind','Etching'])==r['roi']) for k in ['low','high']]
        cohort.append(dict(roi=r['roi'],specimen=r['specimen'],file_id=int(lo['File Name']),low=lo['Dwell Time'],high=hi['Dwell Time']))
    assert len(cohort)==12
    return cohort
if __name__=='__main__':
    cohort=plan();print(cohort[0]);members()
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for path in pool.map(fetch,[f"Images/{t['file_id']}.png" for t in cohort]+[f"Masks/{t['file_id']}_Mask.png" for t in cohort]):print(path.name)
