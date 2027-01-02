"""Bounded OHLC crop diagnostic. Not a verified extractor."""
import argparse, json, re, time
from pathlib import Path
from collections import Counter
from decimal import Decimal
import cv2
import numpy as np
from PIL import Image
import pytesseract

BOXES = {'open':(225,54,282,75),'high':(294,54,350,75),'low':(359,54,416,75),'close':(425,54,483,75)}
TICK = Decimal('0.5')

def parse(raw):
    s=raw.strip().rstrip('.,')
    if not re.fullmatch(r'[0-9][0-9.,]*',s): return None
    strict=bool(re.fullmatch(r'(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)\.[0-9]',s))
    digits=re.sub(r'[^0-9]','',s)
    if len(digits)<2: return None
    v=Decimal(digits).scaleb(-1)
    if v<=0 or v%TICK: return None
    return str(v), 'strict' if strict else 'punctuation'

def inspect(path):
    start=time.perf_counter(); im=np.asarray(Image.open(path).convert('RGB')); h,w=im.shape[:2]
    out={}
    for field,box in BOXES.items():
        readings=[]
        for variant,delta in [('standard',(0,0,0,0)),('tight',(1,2,-2,-6))]:
            x,y,X,Y=[round((v+d)*s) for v,d,s in zip(box,delta,(w/1535,h/862,w/1535,h/862))]
            crop=im[y:Y,x:X].astype('float32'); r,g,b=crop.transpose(2,0,1)
            for channel,a in [('red',r-np.maximum(g,b)),('green',g-np.maximum(r,b)),('gray',crop.mean(2))]:
                a=cv2.normalize(a,None,0,255,cv2.NORM_MINMAX).astype('uint8')
                a=255-cv2.resize(a,None,fx=8,fy=8,interpolation=cv2.INTER_CUBIC)
                a=cv2.copyMakeBorder(a,20,20,20,20,cv2.BORDER_CONSTANT,value=255)
                try:
                    raw=pytesseract.image_to_string(a,config='--psm 7 -c tessedit_char_whitelist=0123456789.,',timeout=3).strip(); error=None
                except RuntimeError as e: raw=''; error=str(e)
                parsed=parse(raw)
                readings.append(dict(variant=variant,channel=channel,raw=raw,candidate=parsed[0] if parsed else None,method=parsed[1] if parsed else None,error=error))
        counts=Counter(r['candidate'] for r in readings if r['candidate'] is not None)
        out[field]=dict(readings=readings,candidates=dict(counts),status='CONFLICT' if len(counts)>1 else 'SINGLE_UNVERIFIED_CANDIDATE' if counts else 'UNRESOLVED',verified=False)
    return dict(file=str(path),dimensions=[w,h],fields=out,seconds=round(time.perf_counter()-start,3),verified=False,production_ready=False,trade_authorized=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('images',nargs='+');p.add_argument('--output',default='OCR_Generalized_Diagnostic.json');a=p.parse_args()
    exe=Path(r'C:\Program Files\Tesseract-OCR\tesseract.exe')
    if exe.is_file(): pytesseract.pytesseract.tesseract_cmd=str(exe)
    results=[]
    for path in a.images:
        result=inspect(path);results.append(result);print(json.dumps(result,indent=2),flush=True)
    Path(a.output).write_text(json.dumps(results,indent=2),encoding='utf-8')
