"""Standalone candidate recovery diagnostic; never certifies OCR or trades."""
import argparse, json, re, os
from decimal import Decimal
from collections import Counter
from pathlib import Path

def recover(readings, *, precision, tick, low, high):
    if precision not in (1,2) or tick <= 0 or low <= 0 or high < low:
        raise ValueError('Invalid explicit price contract')
    votes=[]; rejected=[]
    for r in readings:
        raw=r['raw'].strip(); clean=raw.rstrip('.,')
        if re.fullmatch(r'(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)\.[0-9]{'+str(precision)+r'}',clean):
            value=Decimal(clean.replace(',','')); method='strict'
        elif re.fullmatch(r'[0-9][0-9.,]*',raw):
            digits=re.sub(r'[^0-9]','',raw)
            value=Decimal(digits).scaleb(-precision); method='punctuation_recovery'
        else:
            rejected.append(raw); continue
        if not low <= value <= high or value % tick != 0:
            rejected.append(raw); continue
        votes.append((value,method))
    counts=Counter(v for v,m in votes)
    # Reject disagreement, require all attempts valid and at least 3 votes.
    candidate=next(iter(counts)) if len(counts)==1 and len(votes)==len(readings) and len(votes)>=3 else None
    return dict(candidate=str(candidate) if candidate is not None else None, votes={str(k):v for k,v in counts.items()}, strict_votes=sum(m=='strict' for v,m in votes), recovered_votes=sum(m=='punctuation_recovery' for v,m in votes), rejected=rejected, verified=False, status='PROVISIONAL_CANDIDATE' if candidate is not None else 'UNRESOLVED')

def self_test():
    kw=dict(precision=1,tick=Decimal('0.5'),low=Decimal('43816'),high=Decimal('44221'))
    def run(raw): return recover([dict(raw=r) for r in raw],**kw)
    raw=['43,9925,']*5+['43,9925']*3+['43.9925.']*3+['43,9925.']
    out=run(raw); assert out['candidate']=='43992.5' and out['recovered_votes']==12 and not out['verified']
    assert run(['43,992.5']*3)['strict_votes']==3
    for bad in ['43,9935','43,9924','99,9925','abc','']:
        assert run(raw+[bad])['candidate'] is None
    assert run(raw[:2])['candidate'] is None
    print(json.dumps(out,indent=2)); print('NORMALIZATION SELF-TEST PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('image',nargs='?'); p.add_argument('--precision',type=int); p.add_argument('--tick',type=Decimal); p.add_argument('--low',type=Decimal); p.add_argument('--high',type=Decimal); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test: self_test()
    else:
        if a.image is None or any(v is None for v in (a.precision,a.tick,a.low,a.high)): p.error('image, precision, tick, low and high required')
        import ocr_open_diagnostic as diag
        exe=Path(r'C:\Program Files\Tesseract-OCR\tesseract.exe')
        if exe.is_file(): diag.pytesseract.pytesseract.tesseract_cmd=str(exe)
        result=diag.inspect(a.image)
        result['recovery']=recover(result['readings'],precision=a.precision,tick=a.tick,low=a.low,high=a.high)
        print(json.dumps(result,indent=2))
