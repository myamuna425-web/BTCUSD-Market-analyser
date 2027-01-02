
import json
import time
from pathlib import Path

import pytesseract
from hybrid_ocr_optimized import extract_fields

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

ROOT = Path.home() / "OneDrive/Pictures/Screenshots"

IMAGES = {
    "15M": ROOT / "Screenshot 2026-12-08 151755.png",
    "1H": ROOT / "Screenshot 2026-12-08 151835.png",
    "4H": ROOT / "Screenshot 2026-12-08 151907.png"
}

# Validate file availability
for tf, path in IMAGES.items():
    if not path.is_file():
        raise FileNotFoundError(path)

results = {}
start = time.perf_counter()

for tf, path in IMAGES.items():

    print(f"\nProcessing {tf}...", flush=True)

    image_start = time.perf_counter()

    result = extract_fields(path.read_bytes())

    elapsed = time.perf_counter() - image_start

    results[tf] = {
        "result": result,
        "elapsed_seconds": round(elapsed, 3)
    }

    print(json.dumps(results[tf], indent=2, default=str))

total_seconds = round(time.perf_counter() - start, 2)

report = {
    "results": results,
    "total_seconds": total_seconds,
    "under_30_seconds": total_seconds < 30
}

output = Path("OCR_Generalization_Set01.json")

output.write_text(
    json.dumps(report, indent=2, default=str),
    encoding="utf-8"
)

print("\n" + "=" * 60)
print("GENERALIZATION TEST COMPLETED")
print("=" * 60)
print("Total seconds:", total_seconds)
print("Under 30 seconds:", total_seconds < 30)
print("Report saved:", output.resolve())
