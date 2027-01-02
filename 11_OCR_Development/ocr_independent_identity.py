"""Desktop identity diagnostic only; no trading authority."""
import argparse,json,re
from pathlib import Path
from collections import Counter
import cv2,numpy as np,pytesseract
from PIL import Image

def inspect(path):
    im=np.asarray(Image.open(path).convert('RGB')); h,w=im.shape[:2]
    if not 1.4<=w/h<=2.2: return dict(file=str(path),status='UNSUPPORTED_LAYOUT',fields={})
    evidence=[]
    for field,box in [('symbol',(48,9,132,35)),('exchange',(164,50,214,72)),('exchange',(150,48,222,76)),('timeframe',(640,8,815,35))]:
        x,y,X,Y=[round(v*s) for v,s in zip(box,(w/1535,h/862,w/1535,h/862))]; a=im[y:Y,x:X].astype('int16'); r,g,b=a.transpose(2,0,1)
        channels={'gray':a.mean(2),'neutral':a.min(2)} if field!='timeframe' else {'orange':np.maximum(0,r-g)*((g-b)>10),'orange_alt':np.maximum(0,r-b)*((r-g)>20)*((g-b)>10)}
        for method,z in channels.items():
            z=cv2.normalize(z,None,0,255,cv2.NORM_MINMAX).astype('uint8'); z=255-cv2.resize(z,None,fx=6,fy=6,interpolation=cv2.INTER_CUBIC); z=cv2.copyMakeBorder(z,20,20,20,20,cv2.BORDER_CONSTANT,value=255)
            raw=pytesseract.image_to_string(z,config='--psm 7',timeout=5).strip()
            pattern={'symbol':r'\b[A-Z]{3,12}USD\b','exchange':r'\bDelta\b','timeframe':r'\b(?:15m|1h|4h|1m|5m|3h|1d|3m)\b'}[field]
            vals=sorted(set(v.upper() for v in re.findall(pattern,raw,re.I))); evidence.append(dict(field=field,box=box,method=method,raw=raw,values=vals))
    fields={}
    for field in ('symbol','exchange','timeframe'):
        c=Counter(v for e in evidence if e['field']==field for v in e['values']); fields[field]=next(iter(c)) if len(c)==1 and max(c.values())>=2 else None
    return dict(file=str(path),fields=fields,evidence=evidence,status='DIAGNOSTIC_ONLY',model_ready=False,trade_authorized=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('images',nargs='+');p.add_argument('--output',default='Desktop_Independent_Identity.json');a=p.parse_args(); results=[inspect(x) for x in a.images];Path(a.output).write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
