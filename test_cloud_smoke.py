"""Run locally: python test_cloud_smoke.py; requires deployment requirements and Tesseract."""
from pathlib import Path
from io import BytesIO
import json
import hashlib
import pandas as pd
from PIL import Image
import btcusd_research_app_v10_ocr_candidate as app
from cloud_registration import verify_registration
from integrated_engine import IntegratedEngine
from staging_graph_inference import StagingGraphAdapter
from combined_original_dl import corrected_history
from unified_ocr_connector import desktop_worker, mobile_worker, extract_images
ROOT = Path(__file__).resolve().parent
def main():
    reg=json.loads((ROOT/'Prospective_9I4D6_Registration.json').read_text())
    fp,_=verify_registration(reg)
    assert len(fp['files'])==26 and len(fp['models'])==127
    print('PASS registered artifacts')
    m=IntegratedEngine(project_root=ROOT,trusted_local_models=True).load_models()
    assert m['ml_models_loaded']==3 and m['dl_models_loaded']==10
    print('PASS model loading')
    a=StagingGraphAdapter(ROOT)
    try:a.analyze_history(None,pd.Timestamp(reg['start']))
    except ValueError: pass
    else:raise AssertionError('registration guard failed')
    for direction in ('BUY','SELL'):
        h,t=corrected_history(direction)
        r=a.analyze_history(h,t,graph=True)
        assert r['decision']==direction and r['official_decision'] is None
        assert r['diagnostic_only'] and not r['trade_authorized']
        print('PASS historical fixture',direction)
    for size,worker in [((292,645),mobile_worker),((1535,862),desktop_worker)]:
        b=BytesIO();Image.new('RGB',size,'white').save(b,format='PNG'); data=b.getvalue()
        r=worker(data)
        assert r['image_sha256']==hashlib.sha256(data).hexdigest() and isinstance(r['fields'],dict)
        print('PASS OCR worker contract',size)
if __name__=='__main__':main()
