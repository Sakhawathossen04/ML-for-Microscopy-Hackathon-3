from fetch_archive import B,fetch,members
from select7 import select
from get20 import plan
import json,hashlib,concurrent.futures as cf,time
def main():
    members()
    p=select();q=plan()
    ids=[r['nano'] for r in p]+[r['file_id'] for r in q]+[r['g4'] for r in p]
    names=[n for i in ids for n in [f'Images/{i}.png',f'Masks/{i}_Mask.png']]
    with cf.ThreadPoolExecutor(5) as pool:
        futs={pool.submit(fetch,n):n for n in names}
        for f in cf.as_completed(futs):
            try:f.result()
            except Exception as e:print('RETRY',futs[f],e,flush=True)
    for n in names:fetch(n)
    for path in ['acquisitions.json','voltage_sha.json']:
        for k,h in json.loads((B/path).read_text()).items():assert hashlib.sha256((B/'external'/k.split('/')[-1]).read_bytes()).hexdigest()==h
    print('ALL VERIFIED')
if __name__=='__main__':main()
