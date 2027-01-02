
# ============================================================
# BTCUSD — INDEPENDENT OCR CREDIBILITY AUDIT
# ============================================================

import sys
import time
import json
import math
import importlib.util
from pathlib import Path

import pandas as pd
import pytesseract

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

ROOT = Path.cwd()

OCR_PATH = ROOT / "hybrid_ocr_phase1.py"

SCREENSHOT_DIR = Path(
    r"C:\Users\Yamuna M\OneDrive\Pictures\Screenshots"
)

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

PRICE_TOLERANCE = 0.01

REPORT_DIR = ROOT / "OCR_Credibility_Audit"
REPORT_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------
# 2. LOAD ORIGINAL OCR MODULE
# ------------------------------------------------------------

if not OCR_PATH.exists():
    raise FileNotFoundError(
        f"OCR module not found: {OCR_PATH}"
    )

spec = importlib.util.spec_from_file_location(
    "original_ocr", OCR_PATH
)

ocr = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ocr
spec.loader.exec_module(ocr)

print("=" * 75)
print("BTCUSD — ORIGINAL OCR CREDIBILITY AUDIT")
print("=" * 75)

print("OCR module:", OCR_PATH)
print("Tesseract:", pytesseract.get_tesseract_version())

# ------------------------------------------------------------
# 3. REFERENCE VALUES — MANUALLY READ FROM SCREENSHOTS
# ------------------------------------------------------------

TEST_CASES = [
    {
        "filename": "Screenshot 2026-12-03 123944.png",
        "expected": {
            "symbol": "BTCUSD",
            "exchange": "DELTA",
            "timeframe": "15M",
            "open": 56971.0,
            "high": 57102.5,
            "low": 56466.5,
            "close": 56675.5,
            "volume_display": "474.83K",
            "clock": "01:09:35",
            "timezone": "UTC-6",
            "axis_price": 56675.5,
            "countdown": "05:24",
        },
    },
    {
        "filename": "Screenshot 2026-12-03 123924.png",
        "expected": {
            "symbol": "BTCUSD",
            "exchange": "DELTA",
            "timeframe": "1H",
            "open": 56971.0,
            "high": 57102.5,
            "low": 56466.5,
            "close": 56628.5,
            "volume_display": "464.57K",
            "clock": "01:09:12",
            "timezone": "UTC-6",
            "axis_price": 56628.5,
            "countdown": "50:47",
        },
    },
    {
        "filename": "Screenshot 2026-12-03 123854.png",
        "expected": {
            "symbol": "BTCUSD",
            "exchange": "DELTA",
            "timeframe": "4H",
            "open": 59355.5,
            "high": 59436.5,
            "low": 56037.5,
            "close": 56720.5,
            "volume_display": "7.02M",
            "clock": "01:08:42",
            "timezone": "UTC-6",
            "axis_price": 56720.5,
            "countdown": "51:16",
        },
    },
]

NUMERIC_FIELDS = {
    "open", "high", "low", "close", "axis_price"
}

OHLC_FIELDS = {"open", "high", "low", "close"}

# ------------------------------------------------------------
# 4. VALUE VALIDATION
# ------------------------------------------------------------

def normalize_text(value):

    if value is None:
        return None

    return (
        str(value)
        .upper()
        .replace(" ", "")
        .replace("−", "-")
        .strip()
    )


def compare_value(field, expected, extracted):

    if extracted is None or extracted == "":
        return "MISSING", None

    if field in NUMERIC_FIELDS:

        try:
            actual = float(
                str(extracted).replace(",", "")
            )

            if not math.isfinite(actual):
                return "INCORRECT", None

            error = abs(float(expected) - actual)

            if error <= PRICE_TOLERANCE:
                return "CORRECT", error

            return "INCORRECT", error

        except (TypeError, ValueError):
            return "INCORRECT", None

    if normalize_text(expected) == normalize_text(extracted):
        return "CORRECT", None

    return "INCORRECT", None


def check_geometry(values):

    try:
        o, h, l, c = [
            float(values[k])
            for k in ["open", "high", "low", "close"]
        ]

        if not all(
            math.isfinite(v) and v > 0
            for v in [o, h, l, c]
        ):
            return False

        return l <= min(o, c) <= max(o, c) <= h

    except (KeyError, TypeError, ValueError):
        return False


# ------------------------------------------------------------
# 5. RUN INDEPENDENT AUDIT
# ------------------------------------------------------------

audit_rows = []
summary_rows = []
raw_reports = []
successful_results = []

for case in TEST_CASES:

    path = SCREENSHOT_DIR / case["filename"]
    expected = case["expected"]
    timeframe = expected["timeframe"]

    print("\n" + "=" * 75)
    print("TESTING:", timeframe)
    print("FILE:", path.name)
    print("=" * 75)

    start = time.perf_counter()
    execution_error = None

    try:

        if not path.exists():
            raise FileNotFoundError(str(path))

        result = ocr.extract_fields(
            path.read_bytes()
        )

        successful_results.append(result)

    except Exception as exc:

        execution_error = str(exc)

        result = {
            "status": "execution_error",
            "fields": {},
            "ohlc": {},
            "quality": {},
            "issues": [execution_error],
            "model_ready": False,
        }

    elapsed = time.perf_counter() - start

    fields = result.get("fields", {})
    ohlc = result.get("ohlc", {})
    quality = result.get("quality", {})

    extracted = {
        **fields,
        **ohlc,
    }

    local_rows = []

    for field, expected_value in expected.items():

        extracted_value = extracted.get(field)

        status, error = compare_value(
            field,
            expected_value,
            extracted_value
        )

        confidence = quality.get(
            field, "not_reported"
        )

        false_agreement = (
            status == "INCORRECT"
            and confidence == "agreement"
        )

        row = {
            "Timeframe": timeframe,
            "Field": field,
            "Expected": expected_value,
            "Extracted": extracted_value,
            "Status": status,
            "Absolute_Error": error,
            "OCR_Quality": confidence,
            "False_Agreement": false_agreement,
        }

        local_rows.append(row)
        audit_rows.append(row)

    local_df = pd.DataFrame(local_rows)

    print(local_df.to_string(index=False))

    correct = int(
        (local_df["Status"] == "CORRECT").sum()
    )

    incorrect = int(
        (local_df["Status"] == "INCORRECT").sum()
    )

    missing = int(
        (local_df["Status"] == "MISSING").sum()
    )

    ohlc_df = local_df[
        local_df["Field"].isin(OHLC_FIELDS)
    ]

    ohlc_correct = int(
        (ohlc_df["Status"] == "CORRECT").sum()
    )

    total = len(local_df)

    summary_rows.append({
        "Timeframe": timeframe,
        "Total_Fields": total,
        "Correct": correct,
        "Incorrect": incorrect,
        "Missing": missing,
        "Accuracy_Pct": round(
            100 * correct / total, 2
        ),
        "OHLC_Accuracy_Pct": round(
            100 * ohlc_correct / 4, 2
        ),
        "OHLC_Geometry_Valid": check_geometry(
            extracted
        ),
        "False_Agreements": int(
            local_df["False_Agreement"].sum()
        ),
        "Processing_Seconds": round(elapsed, 2),
        "Execution_Error": execution_error,
        "Model_Ready": result.get(
            "model_ready", False
        ),
    })

    raw_reports.append({
        "filename": case["filename"],
        "expected": expected,
        "result": result,
        "processing_seconds": elapsed,
    })

    print("\nOCR ISSUES:")

    for issue in result.get("issues", []):
        print("-", issue)

    print(f"\nProcessing time: {elapsed:.2f} seconds")


# ------------------------------------------------------------
# 6. TIMEFRAME-WISE PERFORMANCE
# ------------------------------------------------------------

audit_df = pd.DataFrame(audit_rows)
summary_df = pd.DataFrame(summary_rows)

print("\n" + "=" * 75)
print("TIMEFRAME-WISE PERFORMANCE")
print("=" * 75)

print(summary_df.to_string(index=False))


# ------------------------------------------------------------
# 7. FIELD-WISE PERFORMANCE
# ------------------------------------------------------------

field_summary = (
    audit_df.groupby("Field")
    .agg(
        Tests=("Status", "size"),
        Correct=(
            "Status",
            lambda x: (x == "CORRECT").sum()
        ),
        Incorrect=(
            "Status",
            lambda x: (x == "INCORRECT").sum()
        ),
        Missing=(
            "Status",
            lambda x: (x == "MISSING").sum()
        ),
        False_Agreements=(
            "False_Agreement", "sum"
        ),
    )
    .reset_index()
)

field_summary["Accuracy_Pct"] = (
    field_summary["Correct"]
    / field_summary["Tests"]
    * 100
).round(2)

print("\n" + "=" * 75)
print("FIELD-WISE PERFORMANCE")
print("=" * 75)

print(field_summary.to_string(index=False))


# ------------------------------------------------------------
# 8. OVERALL CREDIBILITY
# ------------------------------------------------------------

total = len(audit_df)

correct = int(
    (audit_df["Status"] == "CORRECT").sum()
)

incorrect = int(
    (audit_df["Status"] == "INCORRECT").sum()
)

missing = int(
    (audit_df["Status"] == "MISSING").sum()
)

false_agreements = int(
    audit_df["False_Agreement"].sum()
)

overall_accuracy = 100 * correct / total

coverage = 100 * (correct + incorrect) / total

recognized_accuracy = (
    100 * correct / (correct + incorrect)
    if correct + incorrect else 0
)

ohlc_audit = audit_df[
    audit_df["Field"].isin(OHLC_FIELDS)
]

ohlc_accuracy = (
    100
    * (ohlc_audit["Status"] == "CORRECT").mean()
)

detected_timeframes = [
    r.get("fields", {}).get("timeframe")
    for r in successful_results
]

timeframe_valid = (
    len(detected_timeframes) == 3
    and set(detected_timeframes)
    == {"15M", "1H", "4H"}
)

reference_test_passed = (
    correct == total
    and false_agreements == 0
    and timeframe_valid
    and summary_df["OHLC_Geometry_Valid"].all()
    and summary_df["Execution_Error"].isna().all()
)

print("\n" + "=" * 75)
print("FINAL OCR CREDIBILITY REPORT")
print("=" * 75)

print(f"Total fields tested       : {total}")
print(f"Correct fields            : {correct}")
print(f"Incorrect fields          : {incorrect}")
print(f"Missing fields            : {missing}")
print(f"Overall accuracy          : {overall_accuracy:.2f}%")
print(f"Extraction coverage       : {coverage:.2f}%")
print(f"Recognized-value accuracy : {recognized_accuracy:.2f}%")
print(f"OHLC accuracy             : {ohlc_accuracy:.2f}%")
print(f"False OCR agreements      : {false_agreements}")
print(f"Timeframe batch valid     : {timeframe_valid}")

print(
    f"Total processing time     : "
    f"{summary_df['Processing_Seconds'].sum():.2f}s"
)

print(
    "Reference test status     :",
    "PASS" if reference_test_passed else "FAIL"
)

print("Production readiness      : NOT ESTABLISHED")
print("Completed candles verified: NO")
print("Original OCR modified     : NO")
print("ML/DL models modified     : NO")


# ------------------------------------------------------------
# 9. INCORRECT AND MISSING FIELDS
# ------------------------------------------------------------

failures = audit_df[
    audit_df["Status"] != "CORRECT"
]

print("\n" + "=" * 75)
print("FIELDS REQUIRING CORRECTION")
print("=" * 75)

if failures.empty:
    print("No failures in the reference sample.")
else:
    print(failures.to_string(index=False))


# ------------------------------------------------------------
# 10. SAVE AUDIT REPORTS
# ------------------------------------------------------------

audit_df.to_csv(
    REPORT_DIR / "01_Actual_vs_Extracted.csv",
    index=False
)

summary_df.to_csv(
    REPORT_DIR / "02_Timeframe_Performance.csv",
    index=False
)

field_summary.to_csv(
    REPORT_DIR / "03_Field_Performance.csv",
    index=False
)

failures.to_csv(
    REPORT_DIR / "04_Failed_Extractions.csv",
    index=False
)

with open(
    REPORT_DIR / "05_Raw_OCR_Report.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        raw_reports,
        f,
        indent=2,
        default=str
    )

print("\nReports saved to:", REPORT_DIR)
print("OCR CREDIBILITY AUDIT COMPLETE")
