import json, hashlib
from pathlib import Path
from io import BytesIO
from PIL import Image
from unified_ocr_connector import extract_images, normalize_mobile
ROOT=Path(__file__).parent
paths=sorted((ROOT/'fresh_test').rglob('*.jpeg'))
images=[(p.name,p.read_bytes()) for p in paths]
assert len(images)==3
r=extract_images(images)
assert {x['fields']['timeframe'] for x in r}=={'15M','1H','4H'}
assert all(x['ocr_route']=='MOBILE' and x['fields']['price_mode'] is None and not x['trade_authorized'] for x in r)
assert all(x['fields']['countdown_seconds'] is not None for x in r)
ref=json.loads((ROOT/'Mobile_V3_Independent.json').read_text()); ref={x['sha256']:x for x in ref}
keys=('symbol','exchange','timeframe','open','high','low','close','axis_price','volume_display','clock','timezone')
assert all(x['fields'][k]==ref[x['image_sha256']][k] for x in r for k in keys)
def fake_desktop(b): return {'image_sha256':hashlib.sha256(b).hexdigest(),'fields':{'price_mode':'traded_visible','open':100},'trade_authorized':True}
def desktop_image(i):
    buf=BytesIO(); Image.new('RGB',(1535,862),(i,0,0)).save(buf,format='PNG'); return str(i),buf.getvalue()
d=[desktop_image(i) for i in range(3)]
rd=extract_images(d,desktop=fake_desktop)
assert all(x['ocr_route']=='DESKTOP' and x['fields']['open']==100 and not x['trade_authorized'] for x in rd)
m=extract_images([images[0],d[0],d[1]],mobile=lambda b: next(x for x in r if x['image_sha256']==hashlib.sha256(b).hexdigest()),desktop=fake_desktop)
assert [x['ocr_route'] for x in m]==['MOBILE','DESKTOP','DESKTOP']
for bad in ([images[0]]*3,[images[0],images[1],('bad',b'bad')]):
    try: extract_images(bad)
    except ValueError: pass
    else: raise AssertionError('Invalid input accepted')
(ROOT/'Unified_OCR_Test_Results.json').write_text(json.dumps({'mobile_actual':r,'desktop_mock':rd,'mixed_mock_routes':[x['ocr_route'] for x in m],'mobile_reference_fields_matched':33,'duplicate_rejected':True,'invalid_rejected':True},indent=2))
print('PASS: actual mobile 3; 33 reference fields; mock desktop 3; mixed routing; duplicate and invalid rejection')
