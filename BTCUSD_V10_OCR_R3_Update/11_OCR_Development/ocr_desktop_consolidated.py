"""Diagnostic-only desktop metadata consolidation. Never authorizes trading."""
import argparse, json, re, hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import ocr_desktop_metadata_recovery as metadata
import ocr_header_identity_recovery as header
import ocr_independent_identity as identity
import ocr_exchange_stage2f as exchange
FIELDS=('symbol','exchange','timeframe','clock','timezone','price_mode')
OTHER_EXCHANGES=r'\b(?:Binance|Bybit|OKX|Coinbase|Kraken|Bitget|Bitfinex|KuCoin|Deribit|BitMEX)\b'

def reconcile(reports, scores):
    candidates={k:set() for k in FIELDS}; accepted={k:set() for k in FIELDS}
    for name, report in reports.items():
        for k,v in report.get('fields',{}).items():
            if k in candidates and v is not None: accepted[k].add(v); candidates[k].add(v)
        for k,vs in report.get('conflicts',{}).items():
            if k in candidates: candidates[k].update(vs)
        for row in report.get('evidence',[])+report.get('readings',[]):
            for k,v in row.get('fields',{}).items():
                if k in candidates: candidates[k].add(v)
            if row.get('field') in candidates: candidates[row['field']].update(row.get('values',[]))
            if row.get('kind')=='header' or row.get('field')=='exchange' or name in ('header','exchange'):
                candidates['exchange'].update(v.upper() for v in re.findall(OTHER_EXCHANGES,row.get('raw',''),re.I))
            if row.get('kind')=='toolbar' and re.search(r'\b(?:Mark|Index)\s+Price\b',row.get('raw',''),re.I): candidates['price_mode'].add('other_price_label')
    if reports.get('exchange',{}).get('status')=='EXACT_TOKEN_EVIDENCE': accepted['exchange'].add('DELTA'); candidates['exchange'].add('DELTA')
    ranked=sorted(scores,key=scores.get,reverse=True)
    if len(ranked)>1 and scores[ranked[0]]>=5 and scores[ranked[0]]>2*scores[ranked[1]]:
        accepted['timeframe'].add(ranked[0]); candidates['timeframe'].add(ranked[0])
    fields={k:next(iter(accepted[k])) if len(accepted[k])==1 and len(candidates[k])==1 else None for k in FIELDS}
    return fields,{k:sorted(v) for k,v in candidates.items() if len(v)>1}

def inspect(path):
    im=np.asarray(Image.open(path).convert('RGB')); h,w=im.shape[:2]
    if not 1.4<=w/h<=2.2: return dict(file=str(path),status='UNSUPPORTED_LAYOUT',fields=dict.fromkeys(FIELDS),trade_authorized=False)
    scores={}
    for tf,x in {'15M':712,'1H':740,'4H':784}.items():
        a=im[round(16*h/862):round(32*h/862),round((x-8)*w/1535):round((x+8)*w/1535)].astype(int); r,g,b=a.transpose(2,0,1)
        scores[tf]=int(((r>140)&(r-g>25)&(g-b>15)).sum())
    reports={k:m.inspect(path) for k,m in [('metadata',metadata),('header',header),('identity',identity),('exchange',exchange)]}
    fields,conflicts=reconcile(reports,scores)
    return dict(file=str(path),image_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),fields=fields,conflicts=conflicts,toolbar_scores=scores,reports=reports,status='DIAGNOSTIC_ONLY',model_ready=False,production_ready=False,trade_authorized=False)

def self_test():
    r={'metadata':{'fields':{'exchange':'DELTA','timeframe':'1H'}},'header':{'evidence':[{'raw':'BTCUSD 1h Binance'}]}}
    f,c=reconcile(r,{'15M':0,'1H':30,'4H':0}); assert f['exchange'] is None and f['timeframe']=='1H'
    f,c=reconcile(r,{'15M':30,'1H':0,'4H':0}); assert f['timeframe'] is None
    assert reconcile({}, {})[0]==dict.fromkeys(FIELDS)
    print('PASS: 3 synthetic reconciliation checks')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('images',nargs='*');p.add_argument('--self-test',action='store_true');p.add_argument('--output',default='Desktop_Consolidated.json');a=p.parse_args()
    if a.self_test:self_test()
    results=[]
    for path in a.images:
        result=inspect(path);results.append(result);print(Path(path).name,result['fields'],result.get('conflicts'),flush=True)
        Path(a.output).write_text(json.dumps(results,indent=2),encoding='utf-8')
