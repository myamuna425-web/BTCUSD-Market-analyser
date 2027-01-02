"""Sequential diagnostic bridge. No market/model/journal access."""
import argparse,json,hashlib
from pathlib import Path
from ocr_layout_stage4 import extract as route

def extract(path):
    path=Path(path)
    result=route(path)
    if result['layout']!='DESKTOP' or result['error']:
        return result
    try:
        from staging_ocr_worker import extract as numeric
        data=path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=result['sha256']:
            raise ValueError('Input changed')
        n=numeric(data)
        if n['image_sha256']!=result['sha256']:
            raise ValueError('Numerical hash mismatch')
        f=n['fields']; result['numerical_evidence']=n
        result['fields']['ohlc']={k:f.get(k) for k in ('open','high','low','close')}
        for k in ('volume_display','axis_price','countdown'):
            result['fields'][k]=f.get(k)
        result['missing']=[k for k,v in result['fields'].items() if v is None]
        result['missing'] += ['ohlc.'+k for k,v in result['fields']['ohlc'].items() if v is None]
    except Exception as exc:
        result['error']=f'{type(exc).__name__}: {exc}'
    result.update(model_ready=False,production_ready=False,trade_authorized=False)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('images',nargs='+');p.add_argument('--output',default='Stage5B_Regression.json');a=p.parse_args()
    out=[]
    for path in a.images:
        r=extract(path);out.append(r);print(r['file'],r['fields'],r['error'],flush=True)
        Path(a.output).write_text(json.dumps(out,indent=2,default=str),encoding='utf-8')
