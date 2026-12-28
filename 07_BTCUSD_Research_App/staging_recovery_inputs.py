"""Screenshot evidence and API corroboration; never authorizes inference."""
import hashlib, re
from datetime import datetime, timezone, timedelta
import pandas as pd
from screenshot_identity_validator import inspect

# Windows screenshot filenames in this workspace use India local time.
FILENAME_TZ = timezone(timedelta(hours=5, minutes=30))
PERIOD = {'15M':'15min','1H':'1h','4H':'4h'}

def resolve_recovery(images, results, now=None):
    now = pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)
    names = {hashlib.sha256(data).hexdigest(): name for name,data in images}
    if len(images)!=3 or len(names)!=3 or len(results)!=3 or {r.get('image_sha256') for r in results}!=set(names):
        raise ValueError('Three distinct matching screenshots required')
    if {r['fields'].get('timeframe') for r in results}!=set(PERIOD):
        raise ValueError('Expected 15M, 1H and 4H screenshots')
    evidence=[]
    for r in results:
        f=r['fields']; tf=f['timeframe']; name=names[r['image_sha256']]
        m=re.fullmatch(r'Screenshot (\d{4}-\d{2}-\d{2}) (\d{6})(?:\(\d+\))?\.(?:png|jpg|jpeg|webp)',name,re.I)
        if not m: raise ValueError('Capture date unavailable: retain original Windows screenshot filename')
        local=datetime.strptime(m[1]+m[2],'%Y-%m-%d%H%M%S').replace(tzinfo=FILENAME_TZ)
        z=re.fullmatch(r'UTC([+-])(\d{1,2})(?::(\d{2}))?',f.get('timezone') or '')
        if not z: raise ValueError('Chart timezone unavailable')
        mins=int(z[2])*60+int(z[3] or 0)
        if mins>840 or int(z[3] or 0)>=60: raise ValueError('Invalid chart timezone')
        tz=timezone(timedelta(minutes=mins*(1 if z[1]=='+' else -1)))
        day=local.astimezone(tz).date()
        options=[inspect(r,tf,str(day+timedelta(days=k))) for k in (-1,0,1)]
        options=[x for x in options if x['capture_utc'] and abs((pd.Timestamp(x['capture_utc'])-pd.Timestamp(local)).total_seconds())<=60]
        if len(options)!=1: raise ValueError(f'{tf}: filename and clock disagree')
        issues=set(options[0]['issues'])
        if f.get('countdown_seconds') is None: issues.discard('COUNTDOWN_UNCONFIRMED')
        issues.discard('PRICE_CONFLICT')
        issues.discard('UNRESOLVED')
        if issues: raise ValueError(f'{tf}: '+', '.join(sorted(issues)))
        e=options[0]; capture=pd.Timestamp(e['capture_utc'])
        if capture>now or pd.Timestamp(local)>now: raise ValueError('Future screenshot timestamp')
        evidence.append(dict(timeframe=tf,capture=capture,decision=pd.Timestamp(e['candidate_decision_utc']),fields=f,file=name))
    if max(e['capture'] for e in evidence)-min(e['capture'] for e in evidence)>pd.Timedelta(minutes=5): raise ValueError('Screenshots span more than five minutes')
    if len({e['decision'] for e in evidence})!=1: raise ValueError('Screenshots span different decision hours')
    return evidence[0]['decision'],evidence


def prepare_inputs(images, results, fetch_evidence, fetch_history, *, now=None):
    """Use only completed decision-time history. OCR snapshot is separate evidence.
    No future envelope fetch, no imputation of forming candle values.
    """
    import math
    from practical_market_data import validate_history
    decision, evidence = resolve_recovery(images, results, now=now)
    history, actual = fetch_history(decision)
    if actual != decision:
        raise ValueError('API decision mismatch')
    validated = validate_history(history, decision)
    if validated['checks'] != 23:
        raise ValueError('Market validation failed')
    audit = {}
    for e in evidence:
        f=e['fields']; tf=e['timeframe']; values={}; issues=[]
        for k in ('open','high','low','close','toolbar_price','axis_price'):
            try:
                v=float(f.get(k))
                if isinstance(f.get(k),bool) or not math.isfinite(v) or v<=0 or v%.5: raise ValueError(k)
                values[k]=v
            except (ValueError,TypeError,OverflowError):
                values[k]=None
                if k in ('open','high','low','close'): issues.append(k.upper()+'_UNAVAILABLE')
        o,h,l,c=(values[k] for k in ('open','high','low','close'))
        if all(v is not None for v in (o,h,l,c)) and not l<=min(o,c)<=max(o,c)<=h: issues.append('OHLC_GEOMETRY_CONFLICT')
        if c is not None and any(values[k] is not None and values[k]!=c for k in ('toolbar_price','axis_price')): issues.append('DISPLAY_PRICE_CONFLICT')
        a=e['capture'].floor(PERIOD[tf])
        # Historical volume is always sourced from the validated API history, not OCR.
        audit[tf]=dict(capture=e['capture'].isoformat(),candle_open=a.isoformat(),ocr=values,issues=issues,volume_display=f.get('volume_display'),volume_approx=f.get('volume_approx'),volume_status='UNVERIFIED_DISPLAY_ONLY',model_input_role='TIMESTAMP_SELECTION_AND_DISPLAY_ONLY',snapshot_verified=False)
    return decision,history,validated,dict(alignment='FILENAME_CLOCK_ALIGNED_API_HISTORY_ONLY',numerical_audit=audit,screenshot_prices_used=False,screenshot_values_role='TIMESTAMP_SELECTION_AND_DISPLAY_ONLY',model_history_source='COMPLETED_DELTA_API_CANDLES',independent_capture_verified=False,production_ready=False,trade_authorized=False)
