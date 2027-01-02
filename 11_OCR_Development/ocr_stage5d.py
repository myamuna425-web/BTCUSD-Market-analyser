"""Isolated field diagnostic for supported desktop header geometry; no inference."""
import argparse, hashlib, json, re
from pathlib import Path
from PIL import Image, ImageOps
import pytesseract
from concurrent.futures import ThreadPoolExecutor
BOXES={'open':(215,54,280,69),'high':(283,54,347,69),'low':(351,54,416,69),'close':(417,54,483,69)}
def extract(path):
 p=Path(path); im=Image.open(p).convert('RGB'); w,h=im.size
 if not 1.55<w/h<1.95: raise ValueError('Unsupported layout')
 readings={}; out={}
 for field,box in BOXES.items():
  crop=im.crop(tuple(round(v*s) for v,s in zip(box,(w/1535,h/862,w/1535,h/862))))
  rows=[]
  for channel in ('gray','red','green'):
   x=ImageOps.autocontrast(crop.convert('L') if channel=='gray' else crop.getchannel(channel[0].upper()))
   x=ImageOps.expand(ImageOps.invert(x).resize((x.width*8,x.height*8)),border=16,fill=255)
   raw=pytesseract.image_to_string(x,config='--psm 7',timeout=8).strip()
   m=re.fullmatch(r'[O0HLC]?\s*(\d{1,3}(?:,\d{3})+\.\d|\d{4,7}\.\d)',raw)
   v=float(m[1].replace(',','')) if m else None
   if v is not None and (v<=0 or v*2!=int(v*2)): v=None
   rows.append(dict(channel=channel,raw=raw,value=v))
  vals=[r['value'] for r in rows if r['value'] is not None]; out[field]=vals[0] if len(vals)>=2 and len(set(vals))==1 else None; readings[field]=rows
 o,h,l,c=out.values(); valid=all(v is not None for v in out.values()) and l<=min(o,c)<=max(o,c)<=h
 return dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),ohlc=out,geometry_valid=valid,readings=readings,model_ready=False,production_ready=False,trade_authorized=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('images',nargs='+');p.add_argument('--output',default='Stage5D_Fields.json');a=p.parse_args()
 with ThreadPoolExecutor(max_workers=3) as pool: results=list(pool.map(extract,a.images))
 Path(a.output).write_text(json.dumps(results,indent=2));print([(r['file'],r['ohlc']) for r in results])
