"""Read-only exchange diagnostic; exact token only, no authorization."""
import argparse,json,re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np,pytesseract
from PIL import Image

def inspect(path):
    im=np.asarray(Image.open(path).convert('RGB')); h,w=im.shape[:2]
    if not 1.4<=w/h<=2.2: return {'file':str(path),'status':'UNSUPPORTED_LAYOUT'}
    rows=[]
    for box in [(150,48,222,76),(164,50,214,72),(155,52,218,70)]:
        x,y,X,Y=[round(v*s) for v,s in zip(box,(w/1535,h/862,w/1535,h/862))]
        a=im[y:Y,x:X].astype(np.int16)
        neutral=a.min(2); chroma=a.max(2)-neutral
        for method,z in [('neutral',neutral),('masked',np.where(chroma<25,neutral,0)),('contrast',np.maximum(0,neutral-chroma))]:
            z=cv2.normalize(z,None,0,255,cv2.NORM_MINMAX).astype('uint8'); z=cv2.resize(z,None,fx=8,fy=8,interpolation=cv2.INTER_CUBIC)
            z=255-z; z=cv2.copyMakeBorder(z,20,20,20,20,cv2.BORDER_CONSTANT,value=255)
            raw=pytesseract.image_to_string(z,config='--psm 7',timeout=5).strip()
            rows.append(dict(box=box,method=method,raw=raw,exact=bool(re.search(r'\bDelta\b',raw,re.I))))
    hits=[r for r in rows if r['exact']]
    return dict(file=str(path),exact_hits=len(hits),distinct_methods=len({r['method'] for r in hits}),status='EXACT_TOKEN_EVIDENCE' if len({r['method'] for r in hits})>=2 else 'UNRESOLVED',readings=rows,trade_authorized=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('images',nargs='+');p.add_argument('--output',default='Exchange_Stage2F.json');a=p.parse_args()
    with ThreadPoolExecutor(max_workers=3) as pool: results=list(pool.map(inspect,a.images))
    Path(a.output).write_text(json.dumps(results,indent=2));print('\n'.join(f"{Path(r['file']).name}: {r['status']} {r.get('exact_hits',0)}" for r in results))
