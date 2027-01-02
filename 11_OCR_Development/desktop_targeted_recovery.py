"""Bounded pixel-based desktop recovery, provisional only.
Retains the existing OHLC selector and market verification gates.
"""
import re
from decimal import Decimal
from collections import Counter
import numpy as np
import cv2
from PIL import Image
import pytesseract

def _ocr(z, *, scale=5, otsu=False, timer=False, normalize=True):
    if normalize:
        z=cv2.normalize(z,None,0,255,cv2.NORM_MINMAX).astype('uint8')
        if np.median(z)<128:z=255-z
    z=cv2.resize(z,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
    if otsu:z=cv2.threshold(z,0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)[1]
    z=cv2.copyMakeBorder(z,20,20,20,20,cv2.BORDER_CONSTANT,value=255)
    try:
        raw=pytesseract.image_to_string(z,config='--psm 7 -c tessedit_char_whitelist='+('0123456789:' if timer else '0123456789,.'),timeout=5).strip()
        return raw,None
    except RuntimeError as e:return '',str(e)

def _strict_price(raw):
    if not re.fullmatch(r'(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)\.[0-9]',raw):return None
    d=Decimal(raw.replace(',',''))
    return str(d) if d>0 and d%Decimal('.5')==0 else None

def background_header_reads(im, field):
    """Suppress background candle strokes using nearby rows of the same image."""
    from ocr_generalized_diagnostic import BOXES
    h,w=im.shape[:2]; x0,y0,X0,Y0=BOXES[field]
    def sx(x):return round(x*w/1535)
    def sy(y):return round(y*h/862)
    records=[]
    for variant,dy,dY in [('column_bg_narrow',3,-7),('column_bg_wide',2,-5)]:
        x,X=sx(x0),sx(X0+1);y,Y=sy(y0+dy),sy(Y0+dY)
        if Y<=y or X<=x or y<sy(5) or Y+sy(5)>h:continue
        crop=im[y:Y,x:X].astype('float32')
        above=np.median(im[sy(y0+dy-5):sy(y0+dy-1),x:X],axis=0)
        below=np.median(im[sy(Y0+dY+1):sy(Y0+dY+5),x:X],axis=0)
        for ref,bg in [('below',below),('both',(above+below)/2)]:
            diff=crop-bg
            sources={'column_luminance':abs(diff.mean(2)),'column_red':abs(diff[:,:,0]),
                     'column_positive':np.maximum(diff,0).max(2)}
            for channel,z in sources.items():
                z=255-cv2.normalize(z,None,0,255,cv2.NORM_MINMAX).astype('uint8')
                raw,error=_ocr(z,scale=7,normalize=False)
                value=_strict_price(raw)
                records.append(dict(variant=variant+'_'+ref,channel=channel,raw=raw,
                                    candidate=value,method='strict' if value is not None else None,error=error))
    return records

def inspect_with_recovery(path, baseline):
    from ocr_targeted_pipeline import inspect_targeted
    from ocr_candidate_validation import select,FIELDS
    report=inspect_targeted(path,baseline)
    pending=[f for f in FIELDS if select(report)['ohlc'][f] is None]
    if pending:
        im=np.asarray(Image.open(path).convert('RGB'))
        for field in pending:
            evidence=report['fields'][field]
            evidence['readings']+=background_header_reads(im,field)
            counts=Counter(r['candidate'] for r in evidence['readings'] if r['candidate'] is not None)
            evidence.update(candidates=dict(counts),status='CONFLICT' if len(counts)>1 else 'SINGLE_UNVERIFIED_CANDIDATE' if counts else 'UNRESOLVED')
    report['background_recovery_fields']=pending
    report['ocr_attempts']=sum(len(v['readings']) for v in report['fields'].values())
    return report

def _agreement(readings, methods):
    sets={m:{v for r,v in readings if r==m and v is not None} for m in methods}
    values=set.union(*sets.values())
    return next(iter(values)) if len(values)==1 and all(s==values for s in sets.values()) else None

def recover_axis(image,fields):
    from hybrid_ocr_phase1 import crop_region,expected_countdown,parse_countdown,format_countdown
    tf=fields.get('timeframe')
    expected=expected_countdown(fields.get('clock'),fields.get('timezone'),tf)
    if expected is None:return None,None,[]
    axis=crop_region(image,(1468,44,1535,763))
    r,g,b=axis.astype('int16').transpose(2,0,1)
    mask=(((r-g>35)&(r-b>20))|((g-r>25)&(g-b>10))).astype('uint8')*255
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,5),np.uint8))
    _,_,stats,_=cv2.connectedComponentsWithStats(mask)
    resolved=[]; reports=[]
    for x,y,w,h,area in stats[1:]:
        if w<axis.shape[1]*.5 or not 12<=h<=55:continue
        # Two-line price badge; shorter volume-only labels do not qualify.
        if h<max(15,round(w*.32)):continue
        rows=[]; pr=[]; tr=[]
        for split in (.45,.5):
            mid=round(h*split); inset=max(1,round(w*.016))
            price_crop=axis[y+1:y+mid+1,x+inset:x+w-inset]
            timer_crop=axis[y+mid-1:y+h-1,x+inset:x+w-inset]
            if not price_crop.size or not timer_crop.size:continue
            for method in ('gray_otsu','min_otsu'):
                z=cv2.cvtColor(price_crop,cv2.COLOR_RGB2GRAY) if method=='gray_otsu' else price_crop.min(2)
                raw,error=_ocr(z,otsu=True); v=_strict_price(raw)
                rows.append(dict(field='price',method=method,split=split,raw=raw,value=v,error=error)); pr.append((method,v))
                z=cv2.cvtColor(timer_crop,cv2.COLOR_RGB2GRAY) if method=='gray_otsu' else timer_crop.min(2)
                raw,error=_ocr(z,otsu=True,timer=True); v=parse_countdown(raw,tf)
                # Keep all syntactically valid candidates; don't fabricate timers.
                rows.append(dict(field='timer',method=method,split=split,raw=raw,value=v,error=error)); tr.append((method,v))
        v=_agreement(pr,('gray_otsu','min_otsu')); t=_agreement(tr,('gray_otsu','min_otsu'))
        reports.append(dict(box=[int(z) for z in (x,y,w,h)],readings=rows,price=v,timer=t))
        if v is not None and t is not None and abs(t-expected)<=3:
            resolved.append((float(v),t))
    unique=set(resolved)
    if len(unique)!=1:return None,None,reports
    price,timer=next(iter(unique))
    # Existing header and toolbar values are only consistency checks, not OCR inputs.
    close,toolbar=fields.get('close'),fields.get('toolbar_price')
    if close!=price or toolbar!=price:return None,None,reports
    if fields.get('axis_price') not in (None,price) or fields.get('countdown_seconds') not in (None,timer):return None,None,reports
    return price,timer,reports

def apply_axis_recovery(result,data):
    import io
    from hybrid_ocr_phase1 import format_countdown
    fields=result['fields']
    if fields.get('axis_price') is not None and fields.get('countdown_seconds') is not None:return result
    with Image.open(io.BytesIO(data)) as im:
        price,timer,report=recover_axis(im.convert('RGB'),fields)
    result['desktop_recovery_diagnostics']=dict(axis=report,accepted=price is not None)
    if price is not None and timer is not None:
        for key,value in [('axis_price',price),('countdown_seconds',timer),('countdown',format_countdown(timer))]:
            if fields.get(key) is None: fields[key]=value
        result.setdefault('quality',{}).update(axis_price='recovered_provisional',countdown='recovered_provisional')
        fields['countdown_valid']=True
        if fields.get('candle_status')=='unknown':fields['candle_status']='forming_indicated'
        d=result.get('combined_diagnostics',{})
        d['metadata_missing']=[key for key in d.get('metadata_missing',[]) if fields.get(key) is None]
    return result
