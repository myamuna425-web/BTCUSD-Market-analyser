"""Mobile OCR candidate. Extraction only; no market authorization."""
import re,json,argparse,hashlib
from pathlib import Path
from PIL import Image,ImageOps
import numpy as np
import cv2,pytesseract
NUM=r'(?:\d{1,3}(?:,\d{3})+|\d+)\.\d'
def price(s):
    if not re.fullmatch(NUM,s): return None
    v=float(s.replace(',','')); return v if v>0 and v*2==round(v*2) else None
def unique(v):
    s={x for x in v if x is not None}; return next(iter(s)) if len(s)==1 else None
def read(im,psm=7):
    g=ImageOps.autocontrast(im.convert('L')); a=np.asarray(g)
    if np.median(a)<128:g=ImageOps.invert(g)
    scale=max(2,min(5,round(1800/g.width)))
    return pytesseract.image_to_string(ImageOps.expand(g.resize((g.width*scale,g.height*scale)),border=12,fill=255),config=f'--psm {psm}',timeout=12).strip()
def recover_price(im):
    # Re-read actual pixels; never insert punctuation into OCR text.
    g=ImageOps.autocontrast(im.convert('L'))
    if np.median(np.asarray(g))<128:g=ImageOps.invert(g)
    g=g.resize((g.width*6,g.height*6),Image.Resampling.LANCZOS)
    g=ImageOps.expand(g,border=24,fill=255)
    raw=pytesseract.image_to_string(g,config='--psm 7 -c tessedit_char_whitelist=0123456789,.',timeout=12).strip()
    return raw,price(raw)

def select_axis(candidates, timeframe):
    valid=[c for c in candidates if c['price'] is not None and c['countdown'] is not None]
    if valid:
        return unique([c['price'] for c in valid]),unique([c['countdown'] for c in valid])
    # A unique two-line label with price-like text and a bounded timer.
    limits={'15M':900,'1H':3600,'4H':14400}
    possible=[]
    for c in candidates:
        t=c['countdown']; p=c['price_raw'].strip(' |:')
        if not t or not re.fullmatch(r'[0-9][0-9,.]{3,}',p):continue
        seconds=0
        for part in t.split(':'):seconds=seconds*60+int(part)
        if 0<=seconds<=limits.get(timeframe,-1):possible.append(c)
    return None,possible[0]['countdown'] if len(possible)==1 else None

def extract(path):
    path=Path(path); im=ImageOps.exif_transpose(Image.open(path)).convert('RGB');w,h=im.size
    if not (w>=320 and h>w and w*h<25000000):raise ValueError('Unsupported portrait image')
    def crop(x,y,X,Y):return im.crop((round(x*w),round(y*h),round(X*w),round(Y*h)))
    raw={'top':read(crop(.015,.05,.83,.24),6),'bottom':read(crop(.02,.94,.98,1),6)}
    top=raw['top']; matches=list(re.finditer(r'\b([A-Z][A-Z0-9]{2,15})\s*[·.\-:]\s*(15m?|1h|4h)\s*[·.\-:]\s*([A-Za-z]+)',top,re.I))
    tf=lambda s:'15M' if s.lower() in ('15','15m') else s.upper()
    symbol=unique([m[1].upper() for m in matches]); exchange=unique([m[3].upper() for m in matches]); timeframe=unique([tf(m[2]) for m in matches]);
    fields={k:unique([price(m[1]) for m in re.finditer(r'(?<![\w.,])'+label+r'\s*('+NUM+r')(?![\d.,])',top,re.I)]) for k,label in zip(('open','high','low','close'),('[O0]{1,2}','H','L','C'))}
    vol=re.findall(r'\bVolume\s+(\d+(?:\.\d+)?)\s*([KMB])\b',top,re.I)
    clock=re.findall(r'\b((?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d)\s*(UTC[+-]\d{1,2}(?::[0-5]\d)?)\b',raw['bottom'])
    a=np.asarray(im).astype(np.int16);r,g,b=a[:,:,0],a[:,:,1],a[:,:,2]; mask=(((r-g>30)&(r-b>25))|((g-r>20)&(g-b>8))).astype('uint8');mask[:int(.1*h)]=0;mask[int(.95*h):]=0;mask[:,:int(.72*w)]=0
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,5),np.uint8));_,_,stats,_=cv2.connectedComponentsWithStats(mask)
    candidates=[]
    for x,y,bw,bh,area in stats[1:]:
        if bw<.08*w or bh<.018*h or bh>.09*h or area<.45*bw*bh:continue
        p=read(im.crop((x,y,x+bw,y+bh//2)),7); t=read(im.crop((x,y+bh//2,x+bw,y+bh)),7)
        v=price(p.strip(' |:')); t=t.strip(' |'); cd=t if re.fullmatch(r'(?:\d{1,2}:)?[0-5]\d:[0-5]\d',t) else None
        recovery_raw=None
        if v is None and cd is not None and re.fullmatch(r'[0-9][0-9,.]{3,}',p.strip(' |:')):
            recovery_raw,recovered=recover_price(im.crop((x,y,x+bw,y+bh//2)))
            if recovered is not None and recovered==fields.get('close'):
                v=recovered
        candidates.append(dict(recovery_raw=recovery_raw,box=[int(z) for z in (x,y,bw,bh)],price_raw=p,countdown_raw=t,price=v,countdown=cd))
    axis_price,countdown=select_axis(candidates,timeframe)
    return dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),layout='MOBILE',symbol=symbol,exchange=exchange,timeframe=timeframe,**fields,volume_display=unique([n+u.upper() for n,u in vol]),clock=unique([c for c,z in clock]),timezone=unique([z for c,z in clock]),axis_price=axis_price,countdown=countdown,raw=raw,axis_candidates=candidates,price_mode=None,capture_timestamp=None,production_ready=False,trade_authorized=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('images',nargs='+');p.add_argument('--output',default='Mobile_Generalized_V3.json');a=p.parse_args();results=[extract(x) for x in a.images];Path(a.output).write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
