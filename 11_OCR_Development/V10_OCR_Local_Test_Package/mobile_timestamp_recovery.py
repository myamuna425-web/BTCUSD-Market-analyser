"""Development gate only. Explicit evidence is not independent verification."""
from datetime import datetime, timezone, timedelta
from mobile_metadata_validator import validate
from screenshot_identity_validator import inspect

def recover(results, evidence=None, *, now=None):
    evidence=evidence or {}
    now=now or datetime.now(timezone.utc)
    if now.tzinfo is None: raise ValueError('Timezone-aware now required')
    if len(results)!=3 or {r.get('fields',{}).get('timeframe') for r in results}!={'15M','1H','4H'}: raise ValueError('Three timeframes required')
    hashes=[r.get('image_sha256') for r in results]
    if len(set(hashes))!=3 or any(not isinstance(h,str) or len(h)!=64 for h in hashes): raise ValueError('Distinct fingerprints required')
    reports=[]; captures=[]; decisions=[]
    for r in results:
        f=r['fields']; h=r['image_sha256']; raw=r.get('mobile_diagnostics',{}); e=evidence.get(h,{})
        if r.get('ocr_route')!='MOBILE' or raw.get('sha256')!=h: raise ValueError('Mobile evidence mismatch')
        if any(raw.get(k)!=f.get(k) for k in ('symbol','exchange','timeframe','open','high','low','close','axis_price','volume_display','clock','timezone')): raise ValueError('Normalized fields mismatch')
        a=validate(raw,e); issues=list(a['unresolved_or_failed']); capture=None; decision=None
        identity=inspect(r,f['timeframe'],e.get('chart_local_date') if a['capture_timestamp_utc'] else None)
        if identity['countdown_consistent'] is not True: issues.append('normalized_countdown_invalid')
        if a['capture_timestamp_utc']:
            capture=datetime.fromisoformat(a['capture_timestamp_utc']); decision=(capture-timedelta(seconds=30)).replace(minute=0,second=0,microsecond=0)
            captures.append(capture); decisions.append(decision)
            if capture>now: issues.append('future_capture')
        reports.append(dict(timeframe=f['timeframe'],sha256=h,capture_utc=capture.isoformat() if capture else None,decision_utc=decision.isoformat() if decision else None,issues=issues,metadata_pass=not issues,price_mode=a['price_mode'],visible_mode_verified=False))
    batch=[]
    if len(captures)!=3: batch.append('capture_dates_unresolved')
    elif max(captures)-min(captures)>timedelta(minutes=5): batch.append('capture_span_exceeded')
    if len(decisions)!=3 or len(set(decisions))!=1: batch.append('common_decision_unresolved')
    passed=not batch and all(r['metadata_pass'] for r in reports)
    return dict(rows=reports,batch_issues=batch,metadata_gate_pass=passed,candidate_decision_utc=decisions[0].isoformat() if passed else None,independent_capture_verified=False,v10_ready=False,production_ready=False,trade_authorized=False)
