"""Provisional geometry routing; not chart identity verification."""
from PIL import Image
from io import BytesIO

def detect_layout(data):
    try:
        with Image.open(BytesIO(data)) as im:
            w,h=im.size; fmt=im.format; im.verify()
        ratio=w/h
        layout='UNKNOWN'
        if fmt in ('PNG','JPEG','WEBP') :
            if min(w,h)>=240 and .40<=ratio<=.55: layout='MOBILE_CANDIDATE'
            elif min(w,h)>=300 and 1.65<=ratio<=1.90: layout='DESKTOP_CANDIDATE'
        return dict(layout=layout,width=w,height=h,aspect_ratio=ratio,format=fmt)
    except (OSError,ValueError,ZeroDivisionError):
        return dict(layout='UNKNOWN')
