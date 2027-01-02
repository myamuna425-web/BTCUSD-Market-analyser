"""Bounded historical corroboration; never supplies model features."""
from datetime import datetime, timedelta, timezone
import hashlib, math, re
from mobile_metadata_validator import validate, PERIOD
from screenshot_identity_validator import inspect

API='https://api.india.delta.exchange/v2/history/candles'

def fetch_candle(session, symbol, tf, start):
    p=PERIOD[tf]
    response=session.get(API,params=dict(symbol=symbol,resolution=tf.lower(),start=start-p,end=start+p),timeout=15)
    response.raise_for_status(); body=response.json()
    if body.get('success') is not True: raise ValueError('API unsuccessful')
    rows=[c for c in body['result'] if int(c['time'])==start]
    if len(rows)!=1: raise ValueError('Candle missing or duplicated')
    return rows[0]

def recover_api(images, results, fetch, *, now=None):
    now=now or datetime.now(timezone.utc)
    if now.tzinfo is None: raise ValueError('Timezone-aware now required')
    hashes={hashlib.sha256(b).hexdigest() for _,b in images}
    if len(images)!=3 or len(hashes)!=3 or len(results)!=3 or {r.get('image_sha256') for r in results}!=hashes: raise ValueError('Image identity mismatch')
    if {r['fields'].get('timeframe') for r in results}!=set(PERIOD): raise ValueError('Three timeframes required')
    for r in results:
        f=r['fields']; raw=r['mobile_diagnostics']
        if r.get('ocr_route')!='MOBILE' or raw.get('sha256')!=r['image_sha256'] or any(raw.get(k)!=f.get(k) for k in ('symbol','exchange','timeframe','open','high','low','close','axis_price','volume_display','clock','timezone')): raise ValueError('OCR identity mismatch')
        a=validate(raw)
        failed=[k for k,v in a['checks'].items() if not v and k not in ('capture_date_evidence','price_mode_evidence','traded_price_compatible')]
        if failed:
            build=raw.get('ocr_build','legacy')
            candidates=raw.get('axis_candidates',[])
            readings=[(str(c.get('price_raw',''))[:50],str(c.get('countdown_raw',''))[:40],str(c.get('recovery_raw',''))[:80],str(c.get('timer_recovery_raw',''))[:120]) for c in candidates[:5]]
            raise ValueError(f"Mobile OCR validation failed [{build}] {f['timeframe']}: {', '.join(failed)}; axis={f.get('axis_price')}, countdown={raw.get('countdown')}, close={f.get('close')}; OCR candidates={readings}")
        if inspect(r,f['timeframe'])['countdown_consistent'] is not True: raise ValueError('Countdown mismatch')
    zones={r['fields']['timezone'] for r in results}
    if len(zones)!=1: raise ValueError('Chart timezone mismatch')
    z=re.fullmatch(r'UTC([+-])(\d{1,2})(?::(\d{2}))?',zones.pop())
    tz=timezone(timedelta(minutes=(int(z[2])*60+int(z[3] or 0))*(1 if z[1]=='+' else -1)))
    # Search the current chart-local date and two previous dates.
    audit=[]; matches=[]; unresolved=[]
    for offset in range(3):
        day=now.astimezone(tz).date()-timedelta(days=offset)
        identities=[inspect(r,r['fields']['timeframe'],str(day)) for r in results]
        captures=[datetime.fromisoformat(i['capture_utc']) for i in identities]
        decisions={i['candidate_decision_utc'] for i in identities}
        if max(captures)>now or max(captures)-min(captures)>timedelta(minutes=5) or len(decisions)!=1: continue
        for symbol in ('BTCUSD','MARK:BTCUSD'):
            states=[]
            for r,i in zip(results,identities):
                f=r['fields']; tf=f['timeframe']; start=int(datetime.fromisoformat(i['candidate_forming_open_utc']).timestamp())
                try:
                    c=fetch(symbol,tf,start)
                    if int(c['time'])!=start: raise ValueError('Wrong candle time')
                    o,h,l=(float(c[k]) for k in ('open','high','low'))
                    if not all(math.isfinite(v) and v>0 for v in (o,h,l)) or not l<=o<=h: raise ValueError('Invalid API candle')
                    state='MATCH' if abs(o-f['open'])<=0.5 and l<=f['low']<=f['close']<=f['high']<=h else 'NO_MATCH'
                except Exception as exc:
                    state='UNKNOWN'; audit.append(dict(date=str(day),symbol=symbol,tf=tf,error=str(exc)))
                states.append(state); audit.append(dict(date=str(day),symbol=symbol,tf=tf,status=state))
            if all(s=='MATCH' for s in states): matches.append((str(day),symbol,next(iter(decisions))))
            elif 'NO_MATCH' not in states: unresolved.append((str(day),symbol))
    if len(matches)!=1 or unresolved or matches[0][1]!='BTCUSD': raise ValueError(f'Mobile metadata unresolved: matches={matches}, unresolved={unresolved}')
    day,symbol,decision=matches[0]
    return decision,dict(alignment='BOUNDED_API_CORROBORATION',chart_local_date=day,price_mode='traded_api_match',metadata_audit=audit,independent_capture_verified=False,screenshot_prices_used=False,production_ready=False,trade_authorized=False)
