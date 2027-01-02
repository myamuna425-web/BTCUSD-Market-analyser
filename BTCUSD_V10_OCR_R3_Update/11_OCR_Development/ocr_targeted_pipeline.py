"""Bounded targeted recovery, development only. Existing validator unchanged."""
import sys, time
from collections import Counter
import cv2
import numpy as np
from PIL import Image
import pytesseract
import ocr_adaptive_pipeline as adaptive
from ocr_generalized_diagnostic import BOXES, parse
from ocr_candidate_validation import select, FIELDS


def targeted(im, field):
    h,w=im.shape[:2]
    x,y,X,Y=[round(v*s) for v,s in zip(BOXES[field],(w/1535,h/862,w/1535,h/862))]
    crop=im[y:Y,x:X].astype('float32')
    r,g,b=crop.transpose(2,0,1)
    # Choose the dominant text colour without using reference prices.
    a=max((r-np.maximum(g,b),g-np.maximum(r,b)),key=lambda z:float(np.percentile(z,95)))
    rows=[]
    for variant,channel,source in [('target_otsu','dominant',a),('target_otsu','luminance',crop.mean(2)),('target_adaptive','dominant',a),('target_adaptive','luminance',crop.mean(2))]:
        z=cv2.normalize(source,None,0,255,cv2.NORM_MINMAX).astype('uint8')
        z=cv2.resize(z,None,fx=10,fy=10,interpolation=cv2.INTER_CUBIC)
        if variant=='target_otsu':
            z=cv2.threshold(z,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)[1]
        else:
            z=cv2.adaptiveThreshold(z,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,31,-5)
        z=cv2.copyMakeBorder(z,24,24,24,24,cv2.BORDER_CONSTANT,value=255)
        try:
            raw=pytesseract.image_to_string(z,config='--psm 7 -c tessedit_char_whitelist=0123456789.,',timeout=3).strip(); error=None
        except RuntimeError as exc:
            raw=''; error=str(exc)
        p=parse(raw)
        rows.append(dict(variant=variant,channel=channel,raw=raw,candidate=p[0] if p else None,method=p[1] if p else None,error=error))
    return rows


def inspect_targeted(path, baseline):
    start=time.perf_counter(); im=np.asarray(Image.open(path).convert('RGB')); h,w=im.shape[:2]
    fields={f:{'readings':adaptive.scan(im,f,'standard')} for f in FIELDS}
    expanded=[]; recovered=[]
    for f in FIELDS:
        if adaptive.needs_more(fields[f]['readings'],baseline['fields'].get(f)):
            fields[f]['readings']+=adaptive.scan(im,f,'tight'); expanded.append(f)
    report=dict(file=str(path),dimensions=[w,h],fields=fields)
    # Recheck unresolved fields only; if geometry has no solution, validator
    # marks all fields unresolved and the bounded fallback checks all of them.
    pending=[f for f in FIELDS if select(report)['ohlc'][f] is None]
    for f in pending:
        if f not in expanded:
            fields[f]['readings']+=adaptive.scan(im,f,'tight'); expanded.append(f)
    pending=[f for f in FIELDS if select(report)['ohlc'][f] is None]
    for f in pending:
        fields[f]['readings']+=targeted(im,f); recovered.append(f)
    for f in FIELDS:
        counts=Counter(r['candidate'] for r in fields[f]['readings'] if r['candidate'] is not None)
        fields[f].update(candidates=dict(counts),status='CONFLICT' if len(counts)>1 else 'SINGLE_UNVERIFIED_CANDIDATE' if counts else 'UNRESOLVED',verified=False)
    report.update(seconds=round(time.perf_counter()-start,3),expanded_fields=expanded,targeted_fields=recovered,ocr_attempts=sum(len(v['readings']) for v in fields.values()),verified=False,production_ready=False,trade_authorized=False)
    return report

if __name__=='__main__':
    adaptive.inspect_adaptive=inspect_targeted
    adaptive.combined.extract_fields=adaptive.extract_fields
    if '--output' not in sys.argv: sys.argv.extend(['--output','OCR_Targeted_Regression.json'])
    adaptive.combined.main()
