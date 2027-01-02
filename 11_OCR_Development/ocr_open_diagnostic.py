"""Read-only direct Open OCR diagnostic. No model or source changes."""
import argparse, json, re, time
from collections import Counter
import cv2
import numpy as np
import pytesseract
from PIL import Image

BOXES = [(226,56,279,69),(226,55,279,70),(226,56,280,68),(225,55,280,69)]
def inspect(path):
    start=time.perf_counter()
    im=np.asarray(Image.open(path).convert('RGB'))
    h,w=im.shape[:2]
    readings=[]
    for box in BOXES:
        x,y,X,Y=[round(v*s) for v,s in zip(box,(w/1535,h/862,w/1535,h/862))]
        c=im[y:Y,x:X].astype(float)
        r,g,b=c.transpose(2,0,1)
        for name,a in [('red',r),('red_diff',r-np.maximum(g,b)),('gray',c.mean(2))]:
            a=cv2.normalize(a,None,0,255,cv2.NORM_MINMAX).astype('uint8')
            a=255-cv2.resize(a,None,fx=8,fy=8,interpolation=cv2.INTER_CUBIC)
            a=cv2.copyMakeBorder(a,20,20,20,20,cv2.BORDER_CONSTANT,value=255)
            raw=pytesseract.image_to_string(a,config='--psm 7 -c tessedit_char_whitelist=0123456789.,',timeout=4).strip()
            clean=raw.rstrip('.,')
            candidate=float(clean.replace(',','')) if re.fullmatch(r'(?:\d{1,3}(?:,\d{3})+|\d{4,7})\.\d{1,2}',clean) else None
            readings.append(dict(box=box,channel=name,raw=raw,candidate=candidate))
    counts=Counter(r['candidate'] for r in readings if r['candidate'] is not None)
    return dict(file=str(path),readings=readings,candidate_counts=dict(counts),verified=False,elapsed_seconds=round(time.perf_counter()-start,2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('images',nargs='+');args=p.parse_args()
    for path in args.images: print(json.dumps(inspect(path),indent=2))
