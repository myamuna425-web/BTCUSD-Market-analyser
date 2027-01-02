"""Development-only adaptive OCR; no market verification or trading authority."""
import copy, json, time, tempfile
from pathlib import Path
from decimal import Decimal
from collections import Counter
import cv2
import numpy as np
from PIL import Image
import pytesseract
from ocr_generalized_diagnostic import BOXES, parse
from ocr_candidate_validation import select, FIELDS
import ocr_combined_pipeline as combined


def scan(im, field, variant):
    h,w=im.shape[:2]
    delta=(0,0,0,0) if variant=='standard' else (1,2,-2,-6)
    x,y,X,Y=[round((v+d)*s) for v,d,s in zip(BOXES[field],delta,(w/1535,h/862,w/1535,h/862))]
    crop=im[y:Y,x:X].astype('float32'); r,g,b=crop.transpose(2,0,1)
    rows=[]
    for channel,a in [('red',r-np.maximum(g,b)),('green',g-np.maximum(r,b)),('gray',crop.mean(2))]:
        a=cv2.normalize(a,None,0,255,cv2.NORM_MINMAX).astype('uint8')
        a=255-cv2.resize(a,None,fx=8,fy=8,interpolation=cv2.INTER_CUBIC)
        a=cv2.copyMakeBorder(a,20,20,20,20,cv2.BORDER_CONSTANT,value=255)
        try:
            raw=pytesseract.image_to_string(a,config='--psm 7 -c tessedit_char_whitelist=0123456789.,',timeout=3).strip(); error=None
        except RuntimeError as e: raw=''; error=str(e)
        p=parse(raw)
        rows.append(dict(variant=variant,channel=channel,raw=raw,candidate=p[0] if p else None,method=p[1] if p else None,error=error))
    return rows


def needs_more(rows, baseline):
    values=[r['candidate'] for r in rows if r.get('candidate') is not None and not r.get('error')]
    return not (baseline is not None and len(values)>=2 and all(Decimal(v)==Decimal(str(baseline)) for v in values) and sum(r.get('method')=='strict' for r in rows)>=2)


def inspect_adaptive(path, baseline):
    start=time.perf_counter(); im=np.asarray(Image.open(path).convert('RGB')); h,w=im.shape[:2]
    fields={f:{'readings':scan(im,f,'standard')} for f in FIELDS}
    expanded=[]
    for f in FIELDS:
        if needs_more(fields[f]['readings'],baseline['fields'].get(f)):
            fields[f]['readings']+=scan(im,f,'tight'); expanded.append(f)
    report=dict(file=str(path),dimensions=[w,h],fields=fields)
    # If joint geometry or evidence fails, expand remaining fields once.
    if select(report)['status']!='PROVISIONAL_COMPLETE':
        for f in FIELDS:
            if f not in expanded:
                fields[f]['readings']+=scan(im,f,'tight'); expanded.append(f)
    for f in FIELDS:
        counts=Counter(r['candidate'] for r in fields[f]['readings'] if r['candidate'] is not None)
        fields[f].update(candidates=dict(counts),status='CONFLICT' if len(counts)>1 else 'SINGLE_UNVERIFIED_CANDIDATE' if counts else 'UNRESOLVED',verified=False)
    report.update(seconds=round(time.perf_counter()-start,3),expanded_fields=expanded,ocr_attempts=sum(len(v['readings']) for v in fields.values()),verified=False,production_ready=False,trade_authorized=False)
    return report


def merge(baseline, diagnostic):
    result=combined.merge(baseline,diagnostic)
    d=result['combined_diagnostics']; selected=d['selection']
    # Retain baseline evidence separately, never promote an ambiguous value.
    d['baseline_comparison']={f:{'baseline':baseline['fields'].get(f),'selected':result['fields'][f],'status':'UNRESOLVED_BASELINE_RETAINED_AS_EVIDENCE' if result['fields'][f] is None else 'AGREES' if result['fields'][f]==baseline['fields'].get(f) else 'DIFFERS'} for f in FIELDS}
    d['adaptive']=True
    return result


def extract_fields(image_input):
    import hybrid_ocr_final as original
    start=time.perf_counter(); exe=Path(r'C:\Program Files\Tesseract-OCR\tesseract.exe')
    if exe.is_file(): pytesseract.pytesseract.tesseract_cmd=str(exe)
    with tempfile.TemporaryDirectory(prefix='btc_adaptive_') as directory:
        previous=tempfile.tempdir; tempfile.tempdir=directory
        try:
            path=Path(directory)/'input_image'; path.write_bytes(image_input)
            t=time.perf_counter(); baseline=original.extract_fields(image_input,use_recovery=False); elapsed=time.perf_counter()-t
            result=merge(baseline,inspect_adaptive(path,baseline))
            result['combined_diagnostics']['baseline_seconds']=round(elapsed,3)
            result['processing_seconds']=round(time.perf_counter()-start,3)
            return result
        finally: tempfile.tempdir=previous

if __name__=='__main__':
    import sys
    combined.extract_fields=extract_fields
    if '--output' not in sys.argv: sys.argv.extend(['--output','OCR_Adaptive_Regression.json'])
    combined.main()
