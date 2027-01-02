import json
import time
from pathlib import Path
from decimal import Decimal

import hybrid_ocr_final as ocr

# ============================================
# 1. CONFIGURATION
# ============================================

ROOT = Path.cwd()

REPORT_PATH = ROOT / "ocr_final_validation_report.json"

SCREENSHOT_DIR = Path(
    r"C:\Users\Yamuna M\OneDrive\Pictures\Screenshots"
)

OUTPUT_PATH = ROOT / "ocr_fresh_accuracy_report.json"

USE_RECOVERY = True

# ============================================
# 2. LOAD REFERENCE VALUES
# ============================================

if not REPORT_PATH.exists():
    raise FileNotFoundError(REPORT_PATH)

with open(REPORT_PATH, "r", encoding="utf-8") as f:
    references = json.load(f)

if not isinstance(references, list):
    raise ValueError("Unexpected reference report format.")

# ============================================
# 3. HELPER FUNCTIONS
# ============================================

def find_screenshot(filename):

    candidates = [
        ROOT / filename,
        SCREENSHOT_DIR / filename
    ]

    stem = Path(filename).stem

    if stem.endswith("(3)"):
        stem = stem[:-3]

    for extension in [".png", ".webp", ".jpg", ".jpeg"]:
        candidates.append(
            SCREENSHOT_DIR / f"{stem}{extension}"
        )

        candidates.append(
            ROOT / f"{stem}{extension}"
        )

    for path in candidates:
        if path.is_file():
            return path

    raise FileNotFoundError(filename)


def normalize(field, value):

    if value is None:
        return None

    if field in [
        "open", "high", "low", "close",
        "toolbar_price", "axis_price"
    ]:
        return Decimal(str(value).replace(",", ""))

    if field == "countdown":
        parts = str(value).split(":")
        seconds = 0

        for part in parts:
            seconds = seconds * 60 + int(part)

        return seconds

    return str(value).strip().upper()


def evaluate(field, expected, actual):

    if actual is None or actual == "":
        return "MISSING"

    try:
        if normalize(field, expected) == normalize(
            field, actual
        ):
            return "CORRECT"

    except (ValueError, TypeError, ArithmeticError):
        pass

    return "INCORRECT"


# ============================================
# 4. FRESH OCR EXECUTION
# ============================================

results = []

totals = {
    "CORRECT": 0,
    "INCORRECT": 0,
    "MISSING": 0,
    "UNAVAILABLE": 0
}

ohlc_totals = {
    "CORRECT": 0,
    "INCORRECT": 0,
    "MISSING": 0
}

failed_images = []
total_start = time.perf_counter()

print("=" * 80)
print("BTCUSD — FRESH OCR ACCURACY TEST")
print("=" * 80)

for reference in references:

    filename = reference["file"]

    print(f"\nSCREENSHOT: {filename}")
    print("-" * 80)

    start = time.perf_counter()

    try:
        path = find_screenshot(filename)

        result = ocr.extract_fields(
            path.read_bytes(),
            use_recovery=USE_RECOVERY
        )

        extracted = result.get("fields", {})

    except Exception as error:

        print(f"EXECUTION ERROR: {error}")

        failed_images.append({
            "file": filename,
            "error": str(error)
        })

        extracted = {}
        result = {}

    elapsed = time.perf_counter() - start

    counts = {
        "CORRECT": 0,
        "INCORRECT": 0,
        "MISSING": 0,
        "UNAVAILABLE": 0
    }

    field_results = []

    print(
        f"{'FIELD':<18}"
        f"{'EXPECTED':<18}"
        f"{'EXTRACTED':<18}"
        f"{'STATUS':<15}"
    )

    print("-" * 80)

    for item in reference["fields"]:

        field = item["field"]
        expected = item["expected"]
        actual = extracted.get(field)

        # Dec 5 15M axis price is visually obscured.
        # Do not treat inferred prices as ground truth.

        if (
            "2026-12-05 220511" in filename
            and field == "axis_price"
        ):
            status = "UNAVAILABLE"
            expected = None

        else:
            status = evaluate(
                field, expected, actual
            )

        counts[status] += 1
        totals[status] += 1

        if field in ["open", "high", "low", "close"]:
            ohlc_totals[status] += 1

        field_results.append({
            "field": field,
            "expected": expected,
            "actual": actual,
            "status": status
        })

        print(
            f"{field:<18}"
            f"{str(expected):<18}"
            f"{str(actual):<18}"
            f"{status:<15}"
        )

    evaluated = (
        counts["CORRECT"]
        + counts["INCORRECT"]
        + counts["MISSING"]
    )

    accuracy = (
        counts["CORRECT"] / evaluated * 100
        if evaluated else 0
    )

    print("-" * 80)
    print(f"Accuracy        : {accuracy:.2f}%")
    print(f"Processing time : {elapsed:.2f} seconds")
    print(f"Model ready     : {result.get('model_ready', False)}")

    results.append({
        "file": filename,
        "counts": counts,
        "accuracy": accuracy,
        "processing_seconds": elapsed,
        "fields": field_results,
        "model_ready": result.get("model_ready", False)
    })


# ============================================
# 5. CONSOLIDATED ACCURACY
# ============================================

correct = totals["CORRECT"]
incorrect = totals["INCORRECT"]
missing = totals["MISSING"]

total = correct + incorrect + missing
recognized = correct + incorrect

accuracy = correct / total * 100 if total else 0

coverage = recognized / total * 100 if total else 0

recognized_accuracy = (
    correct / recognized * 100
    if recognized else 0
)

ohlc_total = sum(ohlc_totals.values())

ohlc_accuracy = (
    ohlc_totals["CORRECT"] / ohlc_total * 100
    if ohlc_total else 0
)

elapsed_total = time.perf_counter() - total_start

print("\n" + "=" * 80)
print("FINAL OCR ACCURACY SUMMARY")
print("=" * 80)

print(f"Screenshots tested      : {len(results)}")
print(f"Execution failures      : {len(failed_images)}")
print(f"Total evaluated fields  : {total}")
print(f"Correct fields          : {correct}")
print(f"Incorrect fields        : {incorrect}")
print(f"Missing fields          : {missing}")
print(f"Unavailable fields      : {totals['UNAVAILABLE']}")

print("-" * 80)

print(f"Overall accuracy        : {accuracy:.2f}%")
print(f"Extraction coverage     : {coverage:.2f}%")
print(f"Recognized accuracy     : {recognized_accuracy:.2f}%")
print(f"OHLC accuracy           : {ohlc_accuracy:.2f}%")
print(f"Total processing time   : {elapsed_total:.2f}s")

print("\n" + "=" * 80)
print("FAILED FIELD DETAILS")
print("=" * 80)

for result in results:

    for field in result["fields"]:

        if field["status"] in ["MISSING", "INCORRECT"]:

            print(
                f"{result['file']} | "
                f"{field['field']} | "
                f"Expected: {field['expected']} | "
                f"Actual: {field['actual']} | "
                f"{field['status']}"
            )

# ============================================
# 6. SAVE FRESH VALIDATION REPORT
# ============================================

summary = {
    "screenshots_tested": len(results),
    "execution_failures": failed_images,
    "total_evaluated_fields": total,
    "counts": totals,
    "overall_accuracy": accuracy,
    "extraction_coverage": coverage,
    "recognized_accuracy": recognized_accuracy,
    "ohlc_accuracy": ohlc_accuracy,
    "ohlc_counts": ohlc_totals,
    "processing_seconds": elapsed_total,
    "independent_exchange_verification": False,
    "results": results
}

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, default=str)

print("\nReport saved:", OUTPUT_PATH)
print("=" * 80)