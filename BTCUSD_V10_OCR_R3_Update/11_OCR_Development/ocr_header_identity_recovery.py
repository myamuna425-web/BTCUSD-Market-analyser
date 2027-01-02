"""Read-only desktop header diagnostic. No model or trading authority."""
import argparse,json,re
from pathlib import Path
from collections import Counter
import cv2,numpy as np,pytesseract
from PIL import Image

def parse(raw):
    out={}
    for key,pattern in [('symbol',r'\b[A-Z]{3,12}USD\b'),('exchange',r'\bDelta\b'),('timeframe',r'(?<![\w.])(?:15m?|1h|4h|60|240)(?![\w.])')]:
        values={m.group().upper() for m in re.finditer(pattern,raw,re.I)}
        if key=='timeframe': values={{'15':'15M','60':'1H','240':'4H'}.get(v,v) for v in values}
        if len(values)==1: out[key]=values.pop()
    return out

def inspect(path):
    im=np.asarray(Image.open(path).convert('RGB')); h,w=im.shape[:2]
    if not 1.4<=w/h<=2.2: return {'file':str(path),'fields':{},'status':'UNSUPPORTED_LAYOUT'}
    evidence=[]
    for box in [(45,49,215,76),(55,53,215,73),(50,51,220,75)]:
        x,y,X,Y=[round(v*s) for v,s in zip(box,(w/1535,h/862,w/1535,h/862))]
        a=im[y:Y,x:X]; gray=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY); neutral=a.min(2)
        for name,z in [('gray',gray),('neutral',neutral)]:
            z=cv2.resize(z,None,fx=6,fy=6,interpolation=cv2.INTER_CUBIC)
            z=255-cv2.normalize(z,None,0,255,cv2.NORM_MINMAX)
            z=cv2.copyMakeBorder(z,16,16,16,16,cv2.BORDER_CONSTANT,value=255)
            try: raw=pytesseract.image_to_string(z,config='--psm 7',timeout=5).strip()
            except RuntimeError: raw=''
            evidence.append({'box':box,'channel':name,'raw':raw,'fields':parse(raw)})
    fields={}; conflicts={}
    for k in ('symbol','exchange','timeframe'):
        counts=Counter(r['fields'][k] for r in evidence if k in r['fields'])
        fields[k]=next(iter(counts)) if len(counts)==1 and max(counts.values())>=2 else None
        if len(counts)>1: conflicts[k]=dict(counts)
    return dict(file=str(path),fields=fields,conflicts=conflicts,evidence=evidence,status='DIAGNOSTIC_ONLY',model_ready=False,trade_authorized=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('images',nargs='+');p.add_argument('--output',default='Desktop_Header_Recovery.json');a=p.parse_args()
    results=[inspect(x) for x in a.images];Path(a.output).write_text(json.dumps(results,indent=2));print([(r['file'],r['fields']) for r in results])
