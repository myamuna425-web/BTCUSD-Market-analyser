"""Sequential staging pipeline; no market verification or trade authorization."""
import argparse
import copy
import json
import tempfile
import time
from pathlib import Path
from decimal import Decimal
import pytesseract
from ocr_generalized_diagnostic import inspect
from ocr_candidate_validation import select, FIELDS


def merge(baseline, diagnostic):
    result = copy.deepcopy(baseline)
    selected = select(diagnostic)
    fields = result['fields']
    old = dict(fields)
    quality = result.setdefault('quality', {})
    for field in FIELDS:
        value = selected['ohlc'][field]
        fields[field] = float(value) if value is not None else None
        quality[field] = 'generalized_provisional' if value is not None else 'unresolved'
    complete = selected['status'] == 'PROVISIONAL_COMPLETE'
    # A contradictory close/axis reading must remain visible.
    close_conflicts = []
    if fields['close'] is not None:
        for key in ('axis_price', 'toolbar_price'):
            if fields.get(key) is not None and Decimal(str(fields[key])) != Decimal(str(fields['close'])):
                close_conflicts.append(key)
    result.update(ohlc={k: fields[k] for k in FIELDS},
                  ohlc_geometry_valid=complete, uncertain=list(FIELDS),
                  model_ready=False, independent_verification=False,
                  production_ready=False, trade_authorized=False,
                  status='review_required')
    result['combined_diagnostics'] = dict(baseline=old, recognition=diagnostic,
        selection=selected, close_conflicts=close_conflicts, extended=False,
        metadata_missing=[k for k in ('symbol','timeframe','exchange','clock','timezone','axis_price','countdown','volume_display') if fields.get(k) is None],
        scope='OHLC_STAGING_ONLY')
    # Original nested diagnostics describe the baseline, not the new OHLC.
    return result


def extract_fields(image_input):
    import hybrid_ocr_final as original
    start = time.perf_counter()
    exe = Path(r'C:\Program Files\Tesseract-OCR\tesseract.exe')
    if exe.is_file():
        pytesseract.pytesseract.tesseract_cmd = str(exe)
    with tempfile.TemporaryDirectory(prefix='btc_combined_') as directory:
        previous = tempfile.tempdir
        tempfile.tempdir = directory
        try:
            path = Path(directory) / 'input_image'
            path.write_bytes(image_input)
            t = time.perf_counter()
            baseline = original.extract_fields(image_input, use_recovery=False)
            baseline_seconds = time.perf_counter() - t
            diagnostic = inspect(path)
            result = merge(baseline, diagnostic)
            result['combined_diagnostics']['baseline_seconds'] = round(baseline_seconds, 3)
            result['processing_seconds'] = round(time.perf_counter()-start, 3)
            return result
        finally:
            tempfile.tempdir = previous


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='OCR_Combined_Regression.json')
    args = parser.parse_args()
    root = Path.home() / 'OneDrive/Pictures/Screenshots'
    sets = {'2026-12-06': {'15M':'135540','1H':'135508','4H':'135609'},
            '2026-12-08': {'15M':'151755','1H':'151835','4H':'151907'}}
    references = {'2026-12-06': {'15M':(43917.5,43976,43816,43868.5),'1H':(43992.5,44221,43816,43843),'4H':(43992.5,44221,43816,43865.5)},
                  '2026-12-08': {'15M':(47818,47827.5,47778,47786),'1H':(47781,48009.5,47686,47777.5),'4H':(47588.5,48009.5,47363,47745)}}
    paths = {(day,tf):root/f'Screenshot {day} {suffix}.png' for day,images in sets.items() for tf,suffix in images.items()}
    for path in paths.values():
        if not path.is_file(): raise FileNotFoundError(path)
    report = {}
    for day, images in sets.items():
        start = time.perf_counter(); results = {}; checks = []
        for tf in images:
            print('Processing', day, tf, flush=True)
            result = extract_fields(paths[day,tf].read_bytes()); results[tf] = result
            for field, expected in zip(FIELDS,references[day][tf]):
                actual = result['fields'][field]
                checks.append(dict(timeframe=tf,field=field,expected=expected,actual=actual,status='MISSING' if actual is None else 'CORRECT' if actual==expected else 'WRONG'))
            print(json.dumps(dict(fields=result['fields'],seconds=result['processing_seconds'],selection=result['combined_diagnostics']['selection']['status']),default=str),flush=True)
        elapsed = time.perf_counter()-start
        summary = dict(correct=sum(c['status']=='CORRECT' for c in checks),wrong=sum(c['status']=='WRONG' for c in checks),missing=sum(c['status']=='MISSING' for c in checks),timeframes_correct=sum(results[tf]['fields'].get('timeframe')==tf for tf in images),seconds=round(elapsed,3),under_30_seconds=elapsed<30)
        report[day]=dict(summary=summary,checks=checks,results=results)
        Path(args.output).write_text(json.dumps(report,indent=2,default=str),encoding='utf-8')
        print(day,json.dumps(summary),flush=True)
    print('Report:',Path(args.output).resolve())

if __name__=='__main__': main()
