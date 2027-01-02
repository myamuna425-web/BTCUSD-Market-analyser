"""Read-only screenshot identity diagnostics. No API, inference or trading."""
import argparse, json, re, hashlib
from pathlib import Path
from datetime import datetime, timezone, timedelta
from decimal import Decimal, InvalidOperation

DURATIONS = {'15M':900,'1H':3600,'4H':14400}

def price(v):
    try:
        p=Decimal(str(v))
        return p if p.is_finite() and p>0 and p%Decimal('0.5')==0 else None
    except (InvalidOperation, ValueError, TypeError):
        return None

def inspect(result, expected_tf, confirmed_local_date=None):
    f=result.get('fields',{}); issues=[]
    tf=f.get('timeframe')
    if tf not in DURATIONS or tf!=expected_tf: issues.append('TIMEFRAME_MISMATCH')
    if f.get('symbol')!='BTCUSD': issues.append('SYMBOL_UNCONFIRMED')
    if f.get('exchange')!='DELTA': issues.append('EXCHANGE_UNCONFIRMED')
    if f.get('price_mode')!='traded_visible': issues.append('TRADED_MODE_NOT_VISIBLE')
    close,toolbar,axis=(price(f.get(k)) for k in ('close','toolbar_price','axis_price'))
    if close is None or toolbar is None: relation='UNRESOLVED'
    elif close!=toolbar or (axis is not None and close!=axis): relation='PRICE_CONFLICT'
    else: relation='CONSISTENT_NOT_PROOF'
    if relation!='CONSISTENT_NOT_PROOF': issues.append(relation)
    capture=None; decision=None; candidate=None; timer_match=None
    try:
        clock=datetime.strptime(f.get('clock') or '', '%H:%M:%S').time()
        z=re.fullmatch(r'UTC([+-])(\d{1,2})(?::(\d{2}))?',f.get('timezone') or '')
        if not z: raise ValueError('timezone')
        offset=int(z[2])*60+int(z[3] or 0)
        if int(z[3] or 0)>=60 or offset>14*60: raise ValueError('timezone')
        tz=timezone(timedelta(minutes=offset*(1 if z[1]=='+' else -1)))
        if confirmed_local_date is None: issues.append('CAPTURE_DATE_UNCONFIRMED')
        else:
            capture=datetime.combine(datetime.strptime(confirmed_local_date,'%Y-%m-%d').date(),clock,tz).astimezone(timezone.utc)
            decision=(capture-timedelta(seconds=30)).replace(minute=0,second=0,microsecond=0)
        if tf in DURATIONS:
            seconds=(clock.hour*3600+clock.minute*60+clock.second)-int(tz.utcoffset(None).total_seconds())
            period=DURATIONS[tf]; remaining=period-seconds%period
            timer=f.get('countdown_seconds')
            if isinstance(timer,int) and not isinstance(timer,bool): timer_match=0<=timer<=period and abs(timer-remaining)<=2
            if timer_match is not True: issues.append('COUNTDOWN_UNCONFIRMED')
            if capture is not None: candidate=datetime.fromtimestamp(int(capture.timestamp())//period*period,timezone.utc)
    except (ValueError,TypeError,OverflowError): issues.append('CLOCK_OR_TIMEZONE_INVALID')
    return {'expected_tf':expected_tf,'recognized_tf':tf,'issues':issues,'price_relation':relation,'countdown_consistent':timer_match,'capture_utc':capture.isoformat() if capture else None,'candidate_forming_open_utc':candidate.isoformat() if candidate else None,'candidate_decision_utc':decision.isoformat() if decision else None,'crosshair_status':f.get('crosshair_status'),'candle_identity_confirmed':False,'price_mode_verified':False,'model_ready':False,'trade_authorized':False,'production_ready':False,'automatic_trading':False}

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',default='OCR_Acceptance_Results.json');p.add_argument('--output',default='OCR_Identity_Audit.json');a=p.parse_args()
    rows=json.loads(Path(a.input).read_text(encoding='utf-8')); reports=[]
    for r in rows:
        path=Path(a.input).resolve().parent/r['file']; verified=path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
        reports.append({'set':r['set'],'file':r['file'],'image_hash_matches':verified,**inspect(r['result'],r['expected_tf'])})
    Path(a.output).write_text(json.dumps(reports,indent=2),encoding='utf-8')
    print('Rows:',len(reports),'hash matches:',sum(r['image_hash_matches'] for r in reports))
    from collections import Counter
    print(Counter(r['price_relation'] for r in reports));print(Counter(i for r in reports for i in r['issues']))
    assert all(not r['model_ready'] and not r['candle_identity_confirmed'] for r in reports)

if __name__=='__main__': main()
