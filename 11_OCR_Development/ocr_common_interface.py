"""Staging adapter only; never grants inference or trading authorization."""
import hashlib, math, re, tempfile
from pathlib import Path
from screenshot_identity_validator import DURATIONS

def normalize(report, data):
    digest=hashlib.sha256(data).hexdigest()
    if report.get('sha256')!=digest: raise ValueError('Screenshot hash mismatch')
    if report.get('error') or report.get('layout') not in ('DESKTOP','MOBILE'): raise ValueError('OCR failed or unsupported layout')
    source=report['fields']; f={k:source.get(k) for k in ('symbol','exchange','timeframe','clock','timezone','price_mode','volume_display','axis_price','countdown')}
    def price(v):
        if isinstance(v,bool): return None
        try: v=float(v)
        except (ValueError,TypeError,OverflowError): return None
        return v if math.isfinite(v) and v>0 and v%0.5==0 else None
    ohlc={k:price((source.get('ohlc') or {}).get(k)) for k in ('open','high','low','close')}
    f.update(ohlc); f['axis_price']=price(f['axis_price'])
    numeric=report.get('numerical_evidence') or {}
    if numeric and numeric.get('image_sha256')!=digest: raise ValueError('Numerical hash mismatch')
    f['toolbar_price']=price(numeric.get('fields',{}).get('toolbar_price'))
    f['countdown_seconds']=None
    timer=f['countdown']
    if isinstance(timer,str) and re.fullmatch(r'(?:\d{1,2}:)?\d{1,3}:[0-5]\d',timer):
        parts=list(map(int,timer.split(':')))
        if len(parts)==2 or parts[1]<60:
            f['countdown_seconds']=sum(v*60**i for i,v in enumerate(reversed(parts)))
    if report['layout']=='MOBILE': f['price_mode']=None
    issues=[]
    for k,expected in [('symbol','BTCUSD'),('exchange','DELTA'),('price_mode','traded_visible')]:
        if f[k]!=expected: issues.append(k.upper()+'_UNCONFIRMED')
    if f['timeframe'] not in DURATIONS: issues.append('TIMEFRAME_UNCONFIRMED')
    if report['layout']=='MOBILE': issues.append('CAPTURE_DATE_UNCONFIRMED')
    return dict(image_sha256=digest,fields=f,ohlc=ohlc,issues=issues,layout=report['layout'],raw=report,model_ready=False,production_ready=False,trade_authorized=False)

def extract_fields(data):
    from ocr_stage5b import extract
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'chart.image'; p.write_bytes(data)
        return normalize(extract(p),data)
