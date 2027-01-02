"""Isolated OCR router. No API, inference, or authorization."""
import hashlib, tempfile, subprocess, os, json, re, sys, shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from ocr_layout_detector import detect_layout
ROOT=Path(__file__).resolve().parent

def normalize_mobile(row, digest):
    if row.get('sha256') != digest: raise ValueError('Mobile fingerprint mismatch')
    fields={k:row.get(k) for k in ('symbol','exchange','timeframe','open','high','low','close','axis_price','volume_display','clock','timezone')}
    timer=row.get('countdown'); seconds=None
    if isinstance(timer,str) and re.fullmatch(r'(?:\d{1,2}:)?[0-5]\d:[0-5]\d',timer):
        seconds=0
        for part in timer.split(':'): seconds=seconds*60+int(part)
        if seconds>{'15M':900,'1H':3600,'4H':14400}.get(fields['timeframe'],-1): seconds=None
    fields.update(countdown_seconds=seconds,toolbar_price=None,volume_approx=None,price_mode=None,crosshair_status=None)
    return dict(fields=fields,image_sha256=digest,mobile_diagnostics=row)

def mobile_worker(data):
    from ocr_mobile_generalized_v3 import extract
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'input.image'; p.write_bytes(data)
        return normalize_mobile(extract(p),hashlib.sha256(data).hexdigest())

def desktop_worker(data):
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'input.image'; p.write_bytes(data); out=Path(tmp)/'output.json'
        if sys.platform == 'win32':
            command=[os.environ.get('CONDA_EXE','conda'),'run','--no-capture-output','-n','ocr_engine','python']
        else:
            # Same isolated worker and extraction logic; Linux already has the OCR dependencies.
            if not shutil.which('tesseract'):
                raise RuntimeError('Tesseract not installed; check packages.txt')
            command=[sys.executable]
        proc=subprocess.run(command+[str(ROOT/'staging_ocr_worker.py'),str(p),str(out)],cwd=ROOT,capture_output=True,text=True,timeout=300)
        if proc.returncode or not out.is_file(): raise RuntimeError('Desktop OCR failed: '+(proc.stderr or proc.stdout)[-1500:])
        return json.loads(out.read_text(encoding='utf-8'))

def extract_images(images, *, mobile=mobile_worker, desktop=desktop_worker):
    images=list(images); hashes=[hashlib.sha256(b).hexdigest() for _,b in images]
    if len(images)!=3 or len(set(hashes))!=3: raise ValueError('Three distinct screenshots required')
    layouts=[detect_layout(b) for _,b in images]
    if any(x['layout']=='UNKNOWN' for x in layouts): raise ValueError('Unsupported screenshot layout')
    def process(i):
        name,data=images[i]; layout=layouts[i]; is_mobile=layout['layout']=='MOBILE_CANDIDATE'
        r=(mobile if is_mobile else desktop)(data)
        if r.get('image_sha256')!=hashes[i]: raise ValueError('Image fingerprint mismatch')
        if not isinstance(r.get('fields'),dict): raise ValueError('Invalid OCR contract')
        return dict(r,file=name,layout_detection=layout,ocr_route='MOBILE' if is_mobile else 'DESKTOP',model_ready=False,independent_verification=False,production_ready=False,trade_authorized=False,automatic_trading=False)
    # Keep existing parallel desktop execution; retry only runtime failures.
    try:
        with ThreadPoolExecutor(max_workers=3) as pool: return list(pool.map(process,range(3)))
    except (RuntimeError,subprocess.TimeoutExpired,OSError):
        return [process(i) for i in range(3)]
