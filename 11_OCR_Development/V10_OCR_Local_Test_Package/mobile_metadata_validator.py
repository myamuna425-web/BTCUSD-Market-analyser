"""Standalone validation; never authorizes trading or changes OCR values."""
import argparse, json, re, math
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

PERIOD = {'15M':900,'1H':3600,'4H':14400}
FIELDS = ('symbol','exchange','timeframe','open','high','low','close','axis_price','volume_display','countdown','clock','timezone')

def validate(row, evidence=None):
    evidence = evidence or {}
    checks = {}
    checks['fields_present'] = all(row.get(k) is not None for k in FIELDS)
    checks['instrument'] = row.get('symbol') == 'BTCUSD' and row.get('exchange') == 'DELTA'
    def numeric(v): return type(v) in (float,int) and math.isfinite(v) and v>0
    o,h,l,c,p = (row.get(k) for k in ('open','high','low','close','axis_price'))
    checks['ohlc'] = all(map(numeric,(o,h,l,c))) and l<=min(o,c)<=max(o,c)<=h
    checks['axis_price'] = numeric(p)
    checks['close_axis_match'] = numeric(c) and numeric(p) and c==p
    checks['volume_format'] = bool(re.fullmatch(r'\d+(?:\.\d+)?[KMB]',str(row.get('volume_display'))))
    timestamp = None; clock = None; tz = None
    try:
        clock = time.fromisoformat(row['clock'])
        m = re.fullmatch(r'UTC([+-])(\d{1,2})(?::([0-5]\d))?',row['timezone'])
        if not m: raise ValueError('timezone')
        offset = int(m[2])*60+int(m[3] or 0)
        if offset>14*60: raise ValueError('offset')
        tz = timezone(timedelta(minutes=offset*(1 if m[1]=='+' else -1)))
    except (ValueError,TypeError,KeyError): clock=None
    checks['clock_timezone'] = clock is not None and tz is not None
    checks['candle_timing'] = False
    delta = None
    if checks['clock_timezone'] and row.get('timeframe') in PERIOD:
        raw = str(row.get('countdown'))
        if re.fullmatch(r'(?:\d{1,2}:)?[0-5]\d:[0-5]\d',raw):
            parts=list(map(int,raw.split(':'))); remaining=sum(v*60**i for i,v in enumerate(reversed(parts)))
            period=PERIOD[row['timeframe']]
            seconds=clock.hour*3600+clock.minute*60+clock.second-int(tz.utcoffset(None).total_seconds())
            expected=period-seconds%period
            delta=remaining-expected
            checks['candle_timing']=0<=remaining<=period and abs(delta)<=2
    # Evidence is explicitly supplied by the caller, not inferred from filenames or crosshairs.
    if checks['clock_timezone'] and evidence.get('date_source') in ('user_confirmed_chart_local_date','verified_chart_local_date'):
        try: timestamp=datetime.combine(date.fromisoformat(evidence['chart_local_date']),clock,tz).astimezone(timezone.utc).isoformat()
        except (ValueError,TypeError,KeyError): pass
    checks['capture_date_evidence']=timestamp is not None
    mode=evidence.get('price_mode') if evidence.get('price_mode_source') in ('user_confirmed_chart_setting','verified_chart_setting') else None
    checks['price_mode_evidence']=mode in ('traded','mark')
    checks['traded_price_compatible']=mode=='traded'
    return {'file':row.get('file'),'sha256':row.get('sha256'),'timeframe':row.get('timeframe'),'checks':checks,'countdown_error_seconds':delta,'capture_timestamp_utc':timestamp,'price_mode':mode if checks['price_mode_evidence'] else None,'metadata_gate_pass':all(checks.values()),'unresolved_or_failed':[k for k,v in checks.items() if not v],'production_ready':False,'trade_authorized':False}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('--evidence');p.add_argument('--output',default='Mobile_Metadata_Validation.json');a=p.parse_args()
    rows=json.loads(Path(a.input).read_text()); evidence=json.loads(Path(a.evidence).read_text()) if a.evidence else {}
    results=[validate(r,evidence.get(r.get('sha256'))) for r in rows]
    Path(a.output).write_text(json.dumps(results,indent=2)); print(json.dumps(results,indent=2))
