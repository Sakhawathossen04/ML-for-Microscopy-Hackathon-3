from fetch_archive import *
from get5 import plan
def download_small(name):
    off,n,size,crc,method=members()[name]
    dest=B/'external'/Path(name).name
    if dest.exists() and zlib.crc32(dest.read_bytes())==crc:return
    stop=min(end,off+n+1024)
    pieces=[(p,min(p+900000,stop)) for p in range(off,stop,900000)]
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        b=b''.join(pool.map(lambda t:part(*t),pieces))
    pos=30+sum(struct.unpack_from('<HH',b,26))
    raw=b[pos:pos+n]
    if method==8:raw=zlib.decompress(raw,-15)
    assert len(raw)==size and zlib.crc32(raw)==crc
    dest.write_bytes(raw);print(name,'done')
if __name__=='__main__':
    members()
    for t in plan():download_small(f"Images/{t['file_id']}.png")
    for t in plan():fetch(f"Masks/{t['file_id']}_Mask.png")
    print('complete')
