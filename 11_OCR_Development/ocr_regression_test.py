
# STEP 9I.5C.4G — OCR REGRESSION TEST

import time
import json
from pathlib import Path
from decimal import Decimal

import pytesseract
import hybrid_ocr_final as ocr
import ocr_open_diagnostic as diag
from ocr_price_recovery import recover

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

ROOT = Path.home() / "OneDrive/Pictures/Screenshots"

IMAGES = {
    "15M": ROOT / "Screenshot 2026-12-06 135540.png",
    "1H": ROOT / "Screenshot 2026-12-06 135508.png",
    "4H": ROOT / "Screenshot 2026-12-06 135609.png"
}

FIELDS = ["open", "high", "low", "close"]

results = {}
start = time.perf_counter()

# PART A — EXTRACTION

for tf, path in IMAGES.items():

    print(f"\nProcessing {tf}...", flush=True)

    if not path.is_file():
        raise FileNotFoundError(path)

    t0 = time.perf_counter()

    result = ocr.extract_fields(
        path.read_bytes(),
        use_recovery=True
    )

    fields = result["fields"]

    if fields.get("timeframe") != tf:
        raise ValueError(f"{tf}: timeframe mismatch")

    before = {k: fields.get(k) for k in FIELDS}
    after = before.copy()

    recovery = None

    # Targeted fallback for the diagnosed 4H crop.
    if (
        tf == "4H"
        and before["open"] is None
        and before["low"] is not None
        and before["high"] is not None
    ):
        diagnostic = diag.inspect(str(path))

        recovery = recover(
            diagnostic["readings"],
            precision=1,
            tick=Decimal("0.5"),
            low=Decimal(str(before["low"])),
            high=Decimal(str(before["high"]))
        )

        if recovery["candidate"] is not None:
            after["open"] = float(recovery["candidate"])

    results[tf] = {
        "before": before,
        "after": after,
        "recovery": recovery,
        "elapsed_seconds": round(
            time.perf_counter() - t0, 2
        )
    }

    print(json.dumps(results[tf], indent=2, default=str))


# PART B — REFERENCE COMPARISON
# Reference prices are introduced only after extraction.

REFERENCE = {
    "15M": [43917.5, 43976, 43816, 43868.5],
    "1H": [43992.5, 44221, 43816, 43843],
    "4H": [43992.5, 44221, 43816, 43865.5]
}

before_correct = 0
after_correct = 0
regressions = 0

print("\n" + "=" * 65)
print("OHLC REGRESSION RESULTS")
print("=" * 65)

for tf, expected_values in REFERENCE.items():

    for field, expected in zip(FIELDS, expected_values):

        before = results[tf]["before"][field]
        after = results[tf]["after"][field]

        b = before is not None and float(before) == expected
        a = after is not None and float(after) == expected

        before_correct += int(b)
        after_correct += int(a)
        regressions += int(b and not a)

        print(
            f"{tf:4} | {field:5} | "
            f"Expected: {expected:8} | "
            f"Extracted: {str(after):8} | "
            f"{'PASS' if a else 'FAIL'}"
        )

summary = {
    "before_correct": before_correct,
    "after_correct": after_correct,
    "total_fields": 12,
    "regressions": regressions,
    "total_seconds": round(time.perf_counter() - start, 2),
    "regression_pass": after_correct == 12 and regressions == 0,
    "independent_verification": False,
    "production_ready": False
}

print("\nFINAL SUMMARY")
print(json.dumps(summary, indent=2))

output = Path("OCR_Regression_9I5C4G.json")

output.write_text(
    json.dumps(
        {"summary": summary, "results": results},
        indent=2,
        default=str
    ),
    encoding="utf-8"
)

print(f"\nReport saved: {output.resolve()}")
