"""Diagnostic-only refinement; original extractor remains unchanged."""
import argparse,json,hashlib,re
from pathlib import Path
import numpy as np
from PIL import Image
import ocr_desktop_consolidated as base

def refine(report,path):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=report['image_sha256']:
        raise ValueError('Image hash mismatch')
    a=np.asarray(Image.open(path).convert('RGB')).astype(int); h,w=a.shape[:2]
    if not 1.4<=w/h<=2.2: raise ValueError('Unsupported desktop layout')
    scores={}
    for label,x,X in [('traded',295,390),('mark',390,470),('funding',470,550),('depth',550,635)]:
        z=a[round(12*h/862):round(32*h/862),round(x*w/1535):round(X*w/1535)]
        r,g,b=z.transpose(2,0,1); scores[label]=int(((r>140)&(r-g>25)&(g-b>15)).sum())
    fields=dict(report['fields']); conflicts=dict(report['conflicts'])
    selector=report['reports']['identity']['fields'].get('symbol')
    # Keep header disagreement visible; selector is diagnostic, not a conflict override.
    raw=[r.get('raw','') for r in report['reports']['metadata']['evidence'] if r.get('kind')=='toolbar']
    ranked=sorted(scores,key=scores.get,reverse=True)
    fields['price_mode']=None
    if ranked[0]=='traded' and scores['traded']>=30 and scores['traded']>3*scores[ranked[1]] and sum(bool(re.search(r'\bTraded Price\b',s,re.I)) for s in raw)>=2:
        fields['price_mode']='traded_visible'; conflicts.pop('price_mode',None)
    return dict(report,fields=fields,conflicts=conflicts,selector_symbol=selector,price_mode_scores=scores,production_ready=False,model_ready=False,trade_authorized=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('images',nargs='+');p.add_argument('--cached');p.add_argument('--output',default='Desktop_Stage2H.json');args=p.parse_args()
    cache={Path(r['file']).name:r for r in json.loads(Path(args.cached).read_text())} if args.cached else {}
    out=[]
    for path in args.images:
        r=cache.get(Path(path).name) or base.inspect(path)
        result=refine(r,path);out.append(result);print(Path(path).name,result['fields'],result['price_mode_scores'])
    Path(args.output).write_text(json.dumps(out,indent=2))
