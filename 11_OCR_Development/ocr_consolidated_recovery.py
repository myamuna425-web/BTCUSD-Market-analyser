"""Diagnostic consolidation of hash-matched prior evidence; not production OCR."""
import json, hashlib, re
from pathlib import Path
from PIL import Image, ImageOps
import pytesseract
import numpy as np
ROOT=Path(__file__).resolve().parent

def load(name):
 return json.loads((ROOT/name).read_text())
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def checked(row,key):
 p=ROOT/row['file']
 if digest(p)!=row[key]: raise ValueError('Image hash mismatch: '+p.name)
 return p

def recover():
 c=load('Stage5C_Header.json'); d={r['file']:r for r in load('Stage5D_Fields.json')}; meta={r['file']:r for r in load('Desktop_Stage2H.json')}; out=[]
 for row in c:
  p=checked(row,'sha256'); other=d[p.name]; checked(other,'sha256'); m=meta[p.name]; checked(m,'image_sha256')
  fields={}; evidence={}
  for k,v in row['ohlc'].items():
   votes={x for x in (v,other['ohlc'][k]) if x is not None}; fields[k]=next(iter(votes)) if len(votes)==1 else None
  im=Image.open(p).convert('RGB'); w,h=im.size
  for k,box in {'open':(225,55,280,68),'high':(294,55,347,68)}.items():
   if fields[k] is not None: continue
   crop=im.crop(tuple(round(v*s) for v,s in zip(box,(w/1535,h/862,w/1535,h/862))))
   reads=[]
   for channel in ('R','G','B'):
    x=ImageOps.autocontrast(crop.getchannel(channel)); x=ImageOps.expand(ImageOps.invert(x).resize((x.width*8,x.height*8)),border=20,fill=255)
    raw=pytesseract.image_to_string(x,config='--psm 7',timeout=8).strip(); match=re.fullmatch(r'\d{1,3}(?:,\d{3})+\.\d|\d{4,7}\.\d',raw)
    val=float(raw.replace(',','')) if match else None
    if val is not None and (val<=0 or val*2!=int(val*2)): val=None
    reads.append({'channel':channel,'raw':raw,'value':val})
   evidence[k]=reads; vals=[r['value'] for r in reads if r['value'] is not None]
   if len(vals)>=2 and len(set(vals))==1: fields[k]=vals[0]
  o,h,l,c1=fields.values(); valid=all(v is not None for v in fields.values()) and l<=min(o,c1)<=max(o,c1)<=h
  out.append(dict(file=p.name,sha256=digest(p),ohlc=fields,geometry_valid=valid,metadata=m['fields'],new_readings=evidence,model_ready=False,production_ready=False,trade_authorized=False))
 mobile=[]
 for r in load('Mobile_Stage3B.json'):
  checked(r,'sha256'); mobile.append(r)
 return {'desktop':out,'mobile_prior_hash_checked':mobile,'scope':'saved evidence plus fresh missing desktop numeric crops; not full regression'}
if __name__=='__main__':
 result=recover(); (ROOT/'Consolidated_Recovery.json').write_text(json.dumps(result,indent=2)); print([(r['file'],r['ohlc'],r['new_readings']) for r in result['desktop']])
