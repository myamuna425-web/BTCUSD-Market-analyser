"""Mobile portrait OCR diagnostic; never authorizes inference or trading."""
import argparse,json,re,hashlib
from pathlib import Path
from PIL import Image,ImageOps
import pytesseract
REGIONS={'header':(25,175,580,220),'ohlc':(25,222,580,258),'volume':(25,290,300,335),'clock':(200,1555,430,1599),'toolbar':(45,95,115,150)}
def extract(path):
    path=Path(path)
    im=Image.open(path).convert('RGB'); w,h=im.size
    if abs(w/h-718/1599)>.02: raise ValueError('Unsupported mobile aspect ratio')
    raw={}
    for name,b in REGIONS.items():
        box=tuple(round(v*(w/718 if i%2==0 else h/1599)) for i,v in enumerate(b))
        x=ImageOps.invert(ImageOps.autocontrast(im.crop(box).convert('L')))
        raw[name]=pytesseract.image_to_string(x.resize((x.width*3,x.height*3)),config='--psm 7',timeout=10).strip()
    header=re.search(r'\b(BTCUSD)\s*[-·]\s*(15m|1h|4h)\s*[-·]\s*(Delta)\b',raw['header'],re.I)
    tf=header.group(2).upper() if header and raw['toolbar'].lower()==header.group(2).lower() else None
    num=r'(\d{1,3}(?:,\d{3})+\.\d|\d+\.\d)'
    m=re.fullmatch(r'[O0]'+num+r'\s+H'+num+r'\s+L'+num+r'\s+C'+num,raw['ohlc'])
    ohlc=None
    if m:
        o,hi,lo,c=[float(v.replace(',','')) for v in m.groups()]
        if 0<lo<=min(o,c)<=max(o,c)<=hi and all(v*2==round(v*2) for v in (o,hi,lo,c)):
            ohlc=dict(open=o,high=hi,low=lo,close=c)
    clock=re.fullmatch(r'((?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d)\s+(UTC[+-]\d{1,2})',raw['clock'])
    volume=re.fullmatch(r'Volume\s+(\d+(?:\.\d+)?)\s*([KM])',raw['volume'],re.I)
    return dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),raw=raw,symbol='BTCUSD' if re.search(r'\bBTCUSD\b',raw['header']) else None,exchange='DELTA' if re.search(r'\bDelta\b',raw['header'],re.I) else None,timeframe=tf,ohlc=ohlc,volume_display=volume.group(1)+volume.group(2) if volume else None,clock=clock.group(1) if clock else None,timezone=clock.group(2) if clock else None,price_mode=None,production_ready=False,trade_authorized=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('images',nargs='+');p.add_argument('--output',default='Mobile_Stage3.json');a=p.parse_args()
    results=[extract(x) for x in a.images];Path(a.output).write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
