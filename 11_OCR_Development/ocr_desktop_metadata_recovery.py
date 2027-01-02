"""Isolated desktop metadata diagnostic; never authorizes trading."""
import argparse, json, re
from pathlib import Path
from datetime import time
from PIL import Image, ImageOps
import pytesseract

REGIONS = {'header':[(.02,.04,.60,.105),(.03,.055,.45,.095)], 'clock':[(.70,.94,.94,1),(.60,.90,.98,1)], 'toolbar':[(0,0,1,.055),(0,0,.8,.065)]}

def parse(kind, raw):
    out={}
    if kind=='header':
        m=re.search(r'\b([A-Z]{3,12}USD)(?:\.P)?\s*[-·.:| ]*\s*(15m(?:in)?|1h|4h|15|60|240)\b',raw,re.I)
        if m:
            out['symbol']=m[1].upper(); out['timeframe']={'15M':'15M','15MIN':'15M','15':'15M','60':'1H','240':'4H','1H':'1H','4H':'4H'}[m[2].upper()]
            if re.search(r'\bDelta\b',raw[m.end():],re.I): out['exchange']='DELTA'
    elif kind=='clock':
        m=re.search(r'\b(\d{2}:\d{2}:\d{2})\s*\(?UTC\s*([+−-])\s*(\d{1,2})(?::(\d{2}))?\b',raw,re.I)
        if m:
            try: time.fromisoformat(m[1])
            except ValueError: return out
            h=int(m[3]); mins=int(m[4] or 0)
            if h<=14 and mins<60 and (h<14 or mins==0):
                out={'clock':m[1],'timezone':'UTC'+m[2].replace('−','-')+str(h)+(f':{mins:02}' if mins else '')}
    elif kind=='toolbar' and re.search(r'\bTraded\s+Price\b',raw,re.I): out['price_mode']='traded_visible'
    return out

def inspect(path):
    im=Image.open(path).convert('L'); w,h=im.size
    if not 1.4<=w/h<=2.2: return {'file':str(path),'status':'UNSUPPORTED_LAYOUT','fields':{}}
    evidence=[]
    for kind,boxes in REGIONS.items():
        for i,box in enumerate(boxes):
            crop=ImageOps.autocontrast(im.crop(tuple(round(v*s) for v,s in zip(box,(w,h,w,h)))))
            crop=crop.resize((crop.width*3,crop.height*3))
            for psm in (6,11):
                raw=pytesseract.image_to_string(crop,config=f'--psm {psm}',timeout=5)
                evidence.append(dict(kind=kind,region=i,psm=psm,raw=raw,fields=parse(kind,raw)))
    fields={}; conflicts={}
    for k in ('symbol','exchange','timeframe','clock','timezone','price_mode'):
        values=[r['fields'][k] for r in evidence if k in r['fields']]
        if len(set(values))>1: conflicts[k]=sorted(set(values))
        fields[k]=values[0] if len(values)>=2 and len(set(values))==1 else None
    return dict(file=str(path),status='DIAGNOSTIC_ONLY',fields=fields,conflicts=conflicts,evidence=evidence,model_ready=False,trade_authorized=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('images',nargs='+',type=Path);p.add_argument('--output',type=Path,default=Path('Desktop_Metadata_Recovery.json'));a=p.parse_args()
    results=[]
    for path in a.images:
        r=inspect(path);results.append(r);print(path.name,r['fields'],flush=True)
    a.output.write_text(json.dumps(results,indent=2),encoding='utf-8')
