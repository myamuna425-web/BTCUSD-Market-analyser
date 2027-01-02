"""Isolated targeted OCR worker; no market verification."""
import sys, json, hashlib
from pathlib import Path

def extract(data):
    import ocr_adaptive_pipeline as adaptive
    from desktop_targeted_recovery import inspect_with_recovery, apply_axis_recovery
    original = adaptive.inspect_adaptive
    try:
        adaptive.inspect_adaptive = inspect_with_recovery
        result = apply_axis_recovery(adaptive.extract_fields(data), data)
    finally:
        adaptive.inspect_adaptive = original
    result.update(image_sha256=hashlib.sha256(data).hexdigest(), model_ready=False,
                  independent_verification=False, production_ready=False, trade_authorized=False)
    return result

if __name__ == '__main__':
    Path(sys.argv[2]).write_text(json.dumps(extract(Path(sys.argv[1]).read_bytes()), default=str), encoding='utf-8')
