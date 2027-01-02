import json,copy
from pathlib import Path
from datetime import datetime,timezone
from mobile_timestamp_recovery import recover
root=Path(__file__).parent
rows=json.loads((root/'Unified_OCR_Test_Results.json').read_text())['mobile_actual']
now=datetime(2026,12,14,tzinfo=timezone.utc)
e={r['image_sha256']:dict(chart_local_date='2026-12-12',date_source='user_confirmed_chart_local_date',price_mode='traded',price_mode_source='user_confirmed_chart_setting') for r in rows}
checks=[]
def test(name,rs,ev,expected,clock=now):
    result=recover(rs,ev,now=clock); assert result['metadata_gate_pass']==expected,name; assert not result['v10_ready'] and not result['trade_authorized']; checks.append(dict(name=name,passed=True,result=result))
test('actual unresolved',rows,{},False)
test('simulated confirmed metadata',rows,e,True)
for key,value in [('price_mode','mark'),('date_source','filename'),('chart_local_date','2026-12-13'),('price_mode_source','guess')]:
    x=copy.deepcopy(e); x[rows[0]['image_sha256']][key]=value; test(key,rows,x,False)
test('future capture',rows,e,False,datetime(2026,12,12,12,tzinfo=timezone.utc))
x=copy.deepcopy(rows); x[0]['fields']['countdown_seconds']=0; test('bad countdown',x,e,False)
(root/'Mobile_Timestamp_Recovery_Results.json').write_text(json.dumps(checks,indent=2)); print(f'{len(checks)}/{len(checks)} PASS'); print(checks[1]['result']['candidate_decision_utc'])
