import json
import time
from pathlib import Path
from decimal import Decimal
import hybrid_ocr_final as ocr

# ============================================================
# STAGE 5B.2 — UNSEEN SCREENSHOT VALIDATION
# ============================================================

ROOT = Path.cwd()

SCREENSHOT_DIR = Path(
    r"C:\Users\Yamuna M\OneDrive\Pictures\Screenshots"
)

OUTPUT_PATH = ROOT / "ocr_unseen_accuracy_report.json"

REFERENCES = {
    "Screenshot 2026-10-24 095350": {
        "timeframe": "4H",
        "open": 83424.5,
        "high": 83908.0,
        "low": 81550.5,
        "close": 81600.0,
        "toolbar_price": 80836.0,
        "axis_price": 80836.0,
        "countdown": "03:36:26",
        "clock": "23:23:33",
        "timezone": "UTC-5"
    },
    "Screenshot 2026-10-24 094934": {
        "timeframe": "1H",
        "open": 83214.0,
        "high": 83633.0,
        "low": 83194.5,
        "close": 83402.0,
        "toolbar_price": 80845.5,
        "axis_price": 80845.5,
        "countdown": "40:41",
        "clock": "23:19:18",
        "timezone": "UTC-5"
    },
    "Screenshot 2026-10-24 094703": {
        "timeframe": "15M",
        "open": 81459.0,
        "high": 81517.5,
        "low": 81403.0,
        "close": 81421.5,
        "toolbar_price": 80855.0,
        "axis_price": 80855.0,
        "countdown": "13:14",
        "clock": "23:16:45",
        "timezone": "UTC-5"
    }
}

OHLC_FIELDS = {
    "open", "high", "low", "close"
}

PRICE_FIELDS = OHLC_FIELDS | {
    "toolbar_price", "axis_price"
}

# ============================================================
# 1. HELPERS
# ============================================================

def find_image(stem):

    for folder in [SCREENSHOT_DIR, ROOT]:

        for extension in [
            ".png", ".webp", ".jpg", ".jpeg"
        ]:

            path = folder / (stem + extension)

            if path.exists():
                return path

    raise FileNotFoundError(stem)


def normalize_timer(value):

    if isinstance(value, (int, float)):
        return int(value) if value == int(value) else None

    parts = str(value).strip().split(":")

    if len(parts) not in [2, 3]:
        return None

    seconds = 0

    for part in parts:
        seconds = seconds * 60 + int(part)

    return seconds


def normalize(field, value):

    if value is None:
        return None

    try:

        if field in PRICE_FIELDS:

            number = Decimal(
                str(value).replace(",", "")
            )

            return number if number.is_finite() else None

        if field == "countdown":
            return normalize_timer(value)

        return (
            str(value)
            .strip()
            .upper()
            .replace("−", "-")
            .replace(" ", "")
        )

    except Exception:
        return None


def compare(field, expected, actual):

    if actual is None:
        return "MISSING"

    expected_value = normalize(field, expected)
    actual_value = normalize(field, actual)

    if actual_value is None:
        return "INCORRECT"

    if expected_value == actual_value:
        return "CORRECT"

    return "INCORRECT"


# ============================================================
# 2. INITIALIZE TEST
# ============================================================

started = time.perf_counter()

reports = []
failures = []

total = 0
correct = 0
incorrect = 0
missing = 0

ohlc_total = 0
ohlc_correct = 0

execution_failures = 0

print("=" * 80)
print("STAGE 5B.2 — UNSEEN SCREENSHOT VALIDATION")
print("=" * 80)

# ============================================================
# 3. SCREENSHOT TESTING
# ============================================================

for stem, expected_fields in REFERENCES.items():

    image_start = time.perf_counter()

    print("\nSCREENSHOT:", stem)
    print("-" * 80)

    error = None
    result = {}

    try:

        path = find_image(stem)

        result = ocr.extract_fields(
            path.read_bytes(),
            use_recovery=True
        )

        actual_fields = result.get("fields", {})

    except Exception as exc:

        execution_failures += 1
        error = repr(exc)
        actual_fields = {}

        print("EXECUTION ERROR:", error)

    image_correct = 0
    image_audit = []

    print(
        f"{'FIELD':<18}"
        f"{'EXPECTED':<18}"
        f"{'EXTRACTED':<18}"
        f"{'STATUS'}"
    )

    print("-" * 80)

    for field, expected in expected_fields.items():

        actual = actual_fields.get(field)

        status = compare(
            field, expected, actual
        )

        total += 1

        if status == "CORRECT":

            correct += 1
            image_correct += 1

        elif status == "MISSING":

            missing += 1

        else:

            incorrect += 1

        if field in OHLC_FIELDS:

            ohlc_total += 1

            if status == "CORRECT":
                ohlc_correct += 1

        row = {
            "file": stem,
            "field": field,
            "expected": expected,
            "actual": actual,
            "status": status
        }

        image_audit.append(row)

        if status != "CORRECT":
            failures.append(row)

        print(
            f"{field:<18}"
            f"{str(expected):<18}"
            f"{str(actual):<18}"
            f"{status}"
        )

    elapsed = time.perf_counter() - image_start

    accuracy = (
        image_correct / len(expected_fields) * 100
    )

    print("-" * 80)
    print(f"Accuracy        : {accuracy:.2f}%")
    print(f"Processing time : {elapsed:.2f}s")
    print("Model ready     :", result.get("model_ready", False))

    reports.append({
        "file": stem,
        "accuracy": accuracy,
        "processing_seconds": elapsed,
        "model_ready": result.get("model_ready", False),
        "error": error,
        "audit": image_audit
    })

# ============================================================
# 4. FINAL METRICS
# ============================================================

recognized = correct + incorrect

overall_accuracy = correct / total * 100

coverage = recognized / total * 100

recognized_accuracy = (
    correct / recognized * 100
    if recognized else 0
)

ohlc_accuracy = (
    ohlc_correct / ohlc_total * 100
)

elapsed = time.perf_counter() - started

summary = {
    "screenshots_tested": len(reports),
    "execution_failures": execution_failures,
    "evaluated_fields": total,
    "correct_fields": correct,
    "incorrect_fields": incorrect,
    "missing_fields": missing,
    "overall_accuracy": overall_accuracy,
    "extraction_coverage": coverage,
    "recognized_accuracy": recognized_accuracy,
    "ohlc_accuracy": ohlc_accuracy,
    "total_processing_seconds": elapsed,
    "average_processing_seconds": elapsed / len(reports),
    "accuracy_test_passed": (
        overall_accuracy >= 98
        and ohlc_accuracy == 100
        and incorrect == 0
        and execution_failures == 0
    ),
    "independent_market_data_verified": False,
    "production_ready": False
}

print("\n" + "=" * 80)
print("FINAL UNSEEN OCR ACCURACY SUMMARY")
print("=" * 80)

for key, value in summary.items():

    if isinstance(value, float):
        value = round(value, 2)

    print(f"{key:<38}: {value}")

print("\n--- FAILED FIELD DETAILS ---")

if failures:

    for row in failures:

        print(
            row["file"],
            "|", row["field"],
            "| Expected:", row["expected"],
            "| Actual:", row["actual"],
            "|", row["status"]
        )

else:

    print("No failed fields.")

# ============================================================
# 5. SAVE REPORT
# ============================================================

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:

    json.dump(
        {
            "stage": "5B.2",
            "summary": summary,
            "reports": reports,
            "failures": failures
        },
        f,
        indent=4,
        default=str
    )

print("\nReport saved:", OUTPUT_PATH)
print("=" * 80)