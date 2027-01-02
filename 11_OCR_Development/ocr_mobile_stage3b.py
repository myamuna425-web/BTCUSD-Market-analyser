"""Mobile diagnostic extension; no inference or trading authorization."""
import argparse,json,re
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
import pytesseract
from ocr_mobile_stage3 import extract as base_extract

def extract(path):
    result=base_extract(path)
    im=Image.open(path).convert('RGB').resize((718,1599))
    def read(box,psm=7,invert=True):
        x=ImageOps.autocontrast(im.crop(box).convert('L'))
        if invert: x=ImageOps.invert(x)
        return pytesseract.image_to_string(x.resize((x.width*4,x.height*4)),config=f'--psm {psm}',timeout=10).strip()
    toolbar=read((55,103,135,141))
    header=re.search(r'\bBTCUSD\s*[-·]\s*(15m?|1h|4h)\s*[-·]\s*Delta\b',result['raw']['header'],re.I)
    normalize=lambda x: '15M' if x.lower() in ('15','15m') else x.upper()
    votes={normalize(x) for x in (toolbar,result['raw']['toolbar']) if re.fullmatch(r'15m|1h|4h',x,re.I)}
    result['timeframe']=normalize(header.group(1)) if header and votes=={normalize(header.group(1))} else None
    result['raw']['toolbar_tight']=toolbar
    a=np.asarray(im).astype(int);r,g,b=a[:,:,0],a[:,:,1],a[:,:,2]
    mask=((r-g>45)&(r-b>35))|((g-r>35)&(g-b>10))
    rows=np.where(mask[:,590:705].sum(axis=1)>85)[0]
    groups=np.split(rows,np.where(np.diff(rows)>1)[0]+1)
    candidates=[]
    for z in groups:
        if len(z)<=40 or z[0]<165: continue
        raw=read((590,int(z[0]),706,int(z[-1])+1),6,False)
        lines=raw.splitlines(); price=None; countdown=None
        if len(lines)==2:
            m=re.fullmatch(r'\d{1,3}(?:,\d{3})+\.\d|\d+\.\d',lines[0].strip())
            if m: price=float(m.group().replace(',',''))
            if re.fullmatch(r'(?:\d{1,2}:)?[0-5]\d:[0-5]\d',lines[1].strip()): countdown=lines[1].strip()
        candidates.append(dict(raw=raw,price=price,countdown=countdown))
    result['axis_candidates']=candidates
    result['axis_price']=result['countdown']=None
    if len(candidates)==1:
        c=candidates[0];result['axis_price']=c['price'];result['countdown']=c['countdown']
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('images',nargs='+');p.add_argument('--output',default='Mobile_Stage3B.json');a=p.parse_args()
    results=[extract(x) for x in a.images];Path(a.output).write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
