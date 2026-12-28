"""Diagnostic router only. Layout classification is not chart authentication."""
import argparse, hashlib, json
from pathlib import Path
from PIL import Image

FIELDS=('symbol','exchange','timeframe','clock','timezone','price_mode','ohlc','volume_display','axis_price','countdown')

def detect(path):
    with Image.open(path) as im:
        w,h=im.size
    ratio=w/h
    if w>=1000 and h>=600 and abs(ratio-1535/862)<=.08:
        layout='DESKTOP'
    elif w>=500 and h>=1000 and abs(ratio-718/1599)<=.02:
        layout='MOBILE'
    else:
        layout='UNSUPPORTED'
    return dict(layout=layout,width=w,height=h,aspect_ratio=ratio)

def extract(path):
    path=Path(path)
    info=detect(path)
    fields=dict.fromkeys(FIELDS)
    raw=None; error=None
    try:
        if info['layout']=='DESKTOP':
            from ocr_desktop_consolidated import inspect
            from ocr_desktop_stage2h import refine
            raw=refine(inspect(path),path)
            fields.update({k:raw['fields'].get(k) for k in FIELDS})
        elif info['layout']=='MOBILE':
            from ocr_mobile_stage3b import extract as mobile
            raw=mobile(path)
            fields.update({k:raw.get(k) for k in FIELDS})
        else:
            error='Unsupported dimensions'
    except Exception as exc:
        error=f'{type(exc).__name__}: {exc}'
        fields=dict.fromkeys(FIELDS)
    return dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),**info,fields=fields,missing=[k for k,v in fields.items() if v is None],error=error,raw=raw,model_ready=False,production_ready=False,trade_authorized=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('images',nargs='+');p.add_argument('--output',default='Layout_Stage4.json');p.add_argument('--detect-only',action='store_true');a=p.parse_args()
    out=[]
    for path in a.images:
        r=dict(file=Path(path).name,**detect(path)) if a.detect_only else extract(path)
        out.append(r); print(r['file'],r['layout'],r.get('error'),flush=True)
    Path(a.output).write_text(json.dumps(out,indent=2),encoding='utf-8')
