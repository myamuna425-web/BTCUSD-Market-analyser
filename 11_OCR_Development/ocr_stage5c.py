"""Bounded independent header OCR diagnostic; never authorizes inference."""
import re,json,argparse,hashlib
from pathlib import Path
from PIL import Image,ImageOps
import pytesseract
from concurrent.futures import ThreadPoolExecutor

def extract(path):
    path=Path(path); im=Image.open(path).convert('RGB'); w,h=im.size
    if not 1.55<w/h<1.95: raise ValueError('Desktop layout required')
    crop=im.crop(tuple(round(v*s) for v,s in zip((210,49,490,77),(w/1535,h/862,w/1535,h/862))))
    readings=[]
    for channel in ('gray','red','green','blue'):
        x=ImageOps.autocontrast(crop.convert('L') if channel=='gray' else crop.getchannel(channel[0].upper()))
        for scale in (4,6):
            y=ImageOps.invert(x).resize((x.width*scale,x.height*scale))
            raw=pytesseract.image_to_string(y,config='--psm 7',timeout=8).strip()
            fields={}
            for k,l in zip(('open','high','low','close'),('[O0]','H','L','C')):
                m=re.search(l+r'\s*(\d{1,3}(?:,\d{3})+\.\d|\d{4,7}\.\d)(?![\d.,])',raw)
                if m:
                    v=float(m[1].replace(',',''))
                    if v>0 and v*2==int(v*2): fields[k]=v
            readings.append(dict(channel=channel,scale=scale,raw=raw,fields=fields))
    out={}
    for k in ('open','high','low','close'):
        vals={r['fields'][k] for r in readings if k in r['fields']}
        out[k]=next(iter(vals)) if len(vals)==1 and len({r['channel'] for r in readings if k in r['fields']})>=2 else None
    o,h,l,c=(out[k] for k in ('open','high','low','close'))
    geometry=all(v is not None for v in (o,h,l,c)) and l<=min(o,c)<=max(o,c)<=h
    return dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),ohlc=out,geometry_valid=geometry,readings=readings,model_ready=False,production_ready=False,trade_authorized=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('images',nargs='+');p.add_argument('--output',default='Stage5C_Header.json');a=p.parse_args()
    with ThreadPoolExecutor(max_workers=2) as pool: results=list(pool.map(extract,a.images))
    Path(a.output).write_text(json.dumps(results,indent=2));print([(r['file'],r['ohlc'],r['geometry_valid']) for r in results])
