"""Conservative provisional OHLC selection; no independent verification."""
import argparse, json
from decimal import Decimal, InvalidOperation
from itertools import product
from pathlib import Path

FIELDS = ('open','high','low','close')
TICK = Decimal('0.5')

def select(report):
    options = {}
    for field in FIELDS:
        evidence = {}
        for row in report['fields'][field]['readings']:
            if row.get('error') or row.get('candidate') is None or row.get('method') not in ('strict','punctuation'):
                continue
            try:
                value = Decimal(row['candidate'])
                if not value.is_finite() or value <= 0 or value % TICK:
                    continue
            except (InvalidOperation, ValueError, TypeError):
                continue
            key = (row['variant'], row['channel'])
            evidence.setdefault(value, {})[key] = row['method']
        options[field] = evidence
    combos = []
    for o,h,l,c in product(*(options[f] for f in FIELDS)):
        if l <= min(o,c) <= max(o,c) <= h:
            combos.append((o,h,l,c))
    selected, details = {}, {}
    for i, field in enumerate(FIELDS):
        feasible = {combo[i] for combo in combos}
        ranked = []
        for value in feasible:
            rows = options[field][value]
            strict = sum(m == 'strict' for m in rows.values())
            ranked.append(dict(value=str(value), support=len(rows), strict=strict,
                               channels=len({k[1] for k in rows}), variants=len({k[0] for k in rows}), score=len(rows)+strict))
        ranked.sort(key=lambda r:(-r['score'], Decimal(r['value'])))
        best = ranked[0] if ranked else None
        margin = best['score']-ranked[1]['score'] if len(ranked)>1 else None
        # Development thresholds, not calibrated probabilities.
        accepted = bool(best and best['support']>=2 and best['channels']>=2 and
                        (len(ranked)==1 or (best['strict']>=2 and best['variants']>=2 and margin>=3)))
        selected[field] = best['value'] if accepted else None
        details[field] = dict(status='PROVISIONAL' if accepted else 'UNRESOLVED', candidates=ranked, margin=margin,
                              geometry_rejected=[str(v) for v in sorted(set(options[field])-feasible)])
    complete = all(v is not None for v in selected.values())
    if complete and tuple(Decimal(selected[f]) for f in FIELDS) not in combos:
        selected = dict.fromkeys(FIELDS); complete=False
    return dict(file=report.get('file'),ohlc=selected,details=details,valid_combinations=len(combos),
                status='PROVISIONAL_COMPLETE' if complete else 'UNRESOLVED',verified=False,model_ready=False,production_ready=False,trade_authorized=False)

def self_test():
    def rows(values):
        return [dict(candidate=v,method=m,variant='standard' if i<3 else 'tight',channel=('red','green','gray')[i%3]) for i,(v,m) in enumerate(values)]
    s='strict'; p='punctuation'
    report={'fields':{f:{'readings':rows(v)} for f,v in {
        'open':[('47781.0',s),('47781.0',p),(None,None),('47781.0',p),('47781.0',s),('47781.5',p)],
        'high':[('4009.5',s),(None,None),('4099.5',p),('48009.5',p),(None,None),('48009.5',p)],
        'low':[('47686.0',s)]*6,'close':[('47777.5',p)]*6}.items()}}
    result=select(report)
    assert result['ohlc']==dict(zip(FIELDS,['47781.0','48009.5','47686.0','47777.5']))
    assert not result['verified']
    report['fields']['open']['readings']=rows([('47781.0',s),('47781.5',s),(None,None),('47781.0',s),('47781.5',s)])
    assert select(report)['ohlc']['open'] is None
    report['fields']['high']['readings']=[]
    assert select(report)['status']=='UNRESOLVED'
    print('SELF-TEST PASS: 3 cases')

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('report',nargs='?'); parser.add_argument('--self-test',action='store_true'); parser.add_argument('--output',default='OCR_Candidate_Validation.json'); args=parser.parse_args()
    if args.self_test: self_test()
    if args.report:
        data=json.loads(Path(args.report).read_text(encoding='utf-8-sig'))
        results=[select(r) for r in (data if isinstance(data,list) else [data])]
        payload=json.dumps(results,indent=2); Path(args.output).write_text(payload,encoding='utf-8'); print(payload)
