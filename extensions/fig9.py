from pathlib import Path
import csv,sys
from PIL import Image,ImageDraw,ImageFont
def draw(out):
 def read(n):
    with (out/(n+'.csv')).open() as f:return list(csv.DictReader(f))
 data={(r['group'],r['method']):r for r in read('summary')}
 fig=Image.new('RGB',(1320,870),'white');d=ImageDraw.Draw(fig)
 ink='#142f42';green='#007765';red='#bc4a2c';gray='#567080';light='#dce7ed';blue='#416aa0'
 def txt(x,y,s,sz=20,c=ink,b=False,anchor='lm'):
    for name in [('arialbd.ttf' if b else 'arial.ttf'),('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf')]:
        try:font=ImageFont.truetype(name,sz);break
        except OSError:font=ImageFont.load_default(size=sz)
    d.text((x,y),str(s),font=font,fill=c,anchor=anchor)
 txt(44,39,'MIC HACK 3    /    3.19      +      PHASE 9                                        DEVELOPMENT REPLAY',17,green,True)
 txt(44,93,'When did another scan help?',42,ink,True)
 txt(44,149,'The policy flagged all 16 initial errors above 5 pp. It accepted every final measurement.',23,gray)
 for j,(key,label) in enumerate([('20kV','20 kV centres'),('TopBottom','Top and bottom strips')]):
    left=44+637*j
    txt(left,217,label,28,ink,True)
    for off,t in [(0,'Policy'),(231,'MAE (pp)'),(360,'Wrong'),(462,'Extra scans')]:txt(left+off,266,t,18,gray,True)
    for i,(k,nm) in enumerate([('Phase8','Phase 8 single'),('P8_recovery','Phase 8 recovery'),('Always','Always rescan'),('Phase9','Phase 9 adaptive')]):
        r=data[key,k];y=316+i*55;col=green if i==3 else ink
        if i==3:d.rounded_rectangle((left-9,y-25,left+583,y+26),7,fill='#e5f5ef')
        else:d.line((left,y-27,left+577,y-27),fill=light,width=1)
        for off,s in [(0,nm),(238,f"{float(r['mae']):.3f}"),(370,r['wrong']+'/'+r['n']),(505,r['scans'])]:
            txt(left+off,y,s,21,col,i==3)
    txt(left,544,'Decisions by specimen',18,gray,True)
    subset=[r for r in read('primary') if r['group']==key]
    for i,sp in enumerate(['AsCast','Q980_0h_WC','Q980_9h_AC']):
        rs=[r for r in subset if r['specimen']==sp]
        y=587+49*i
        txt(left,y,sp,17,ink)
        for q,r in enumerate(rs):
            x=left+174+q*49
            c=blue if r['trigger']=='0' else green if float(r['initial_error'])>5 else '#d49736'
            d.rounded_rectangle((x,y-17,x+41,y+17),6,fill=c)
            txt(x+20,y,f"{float(r['error']):.1f}",15,'white',True,'mm')
 d.line((44,728,1276,728),fill=light,width=2)
 for x,c,s in [(45,blue,'Stopped on first scan'),(350,green,'Corrected a large error'),(670,'#d49736','Flagged an accurate result')]:
    d.rounded_rectangle((x,748,x+21,769),4,fill=c);txt(x+32,759,s,18,ink)
 txt(44,801,'Tiles show final absolute error in percentage points. Paired strips can share one additional centre scan.',18,gray)
 txt(44,836,'Bachmann et al.  /  Zenodo 21931379  /  CC BY 4.0     •     Three specimens used in policy design.',17,gray)
 fig.save(out/'performance9.png',optimize=True)
if __name__=='__main__':draw(Path(sys.argv[1]))
