# ============================================================
# STAGE 4A — INTELLIGENT CANDIDATE VALIDATION
# ============================================================

import json
import re
import time
import math

from pathlib import Path
from decimal import Decimal
from itertools import product
from collections import Counter

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path.cwd()

BASELINE_PATH = ROOT / "ocr_fresh_accuracy_report.json"

HYBRID_PATH = (
    ROOT / "OCR_Stage3C_Hybrid" / "Stage3C_Report.json"
)

REFERENCE_PATH = ROOT / "ocr_final_validation_report.json"

OUTPUT_DIR = ROOT / "OCR_Stage4A_Validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "Stage4A_Report.json"

OHLC_FIELDS = ["open", "high", "low", "close"]

PRICE_FIELDS = OHLC_FIELDS + [
    "axis_price",
    "toolbar_price"
]

TF_SECONDS = {
    "15M": 900,
    "1H": 3600,
    "4H": 14400
}

# Provisional validation parameters.
# These are not production-certified thresholds.

TIMER_TOLERANCE_SECONDS = 3
AXIS_TOLERANCE_RATIO = 0.0002
MIN_AXIS_TOLERANCE = 2.0

MIN_PADDLE_CONFIDENCE = 0.90
MIN_SCORE_MARGIN = 2.0

started = time.perf_counter()

print("=" * 75)
print("STAGE 4A — INTELLIGENT CANDIDATE VALIDATION")
print("=" * 75)

# ============================================================
# 2. LOAD REPORTS
# ============================================================

def load_json(path):

    if not path.exists():
        raise FileNotFoundError(path)

    with open(path, encoding="utf-8") as f:
        return json.load(f)


baseline_report = load_json(BASELINE_PATH)
hybrid_report = load_json(HYBRID_PATH)
reference_report = load_json(REFERENCE_PATH)

print("\n--- INPUT REPORTS ---")

print("Baseline report: LOADED")
print("Hybrid report: LOADED")
print("Reference report: LOADED")

# ============================================================
# 3. GENERAL HELPERS
# ============================================================

def file_key(filename):

    stem = Path(str(filename)).stem

    return re.sub(
        r"\(\d+\)$",
        "",
        stem
    ).strip().lower()


def normalize_price(value):

    if value is None or isinstance(value, bool):
        return None

    try:

        number = Decimal(
            str(value).replace(",", "").strip()
        )

        if not number.is_finite():
            return None

        if number <= 0:
            return None

        if number != number.quantize(
            Decimal("0.01")
        ):
            return None

        return float(number)

    except Exception:
        return None


def normalize_timer(value, timeframe):

    if timeframe not in TF_SECONDS:
        return None

    if value is None or isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):

        if not math.isfinite(value):
            return None

        if not float(value).is_integer():
            return None

        seconds = int(value)

    else:

        text = str(value).strip()

        if not re.fullmatch(
            r"\d{1,2}:\d{2}(?::\d{2})?",
            text
        ):
            return None

        parts = list(map(int, text.split(":")))

        if parts[-1] >= 60:
            return None

        if len(parts) == 3 and parts[-2] >= 60:
            return None

        seconds = 0

        for part in parts:
            seconds = seconds * 60 + part

    if 0 <= seconds <= TF_SECONDS[timeframe]:
        return seconds

    return None


def normalize(value, field, timeframe=None):

    if field in PRICE_FIELDS:
        return normalize_price(value)

    if field == "countdown":
        return normalize_timer(value, timeframe)

    if value is None:
        return None

    return str(value).strip().upper()


def same_value(a, b):

    if a is None or b is None:
        return False

    return a == b


# ============================================================
# 4. READ BASELINE REPORT STRUCTURE
# ============================================================

def extract_report_rows(report):

    if isinstance(report, list):
        return report

    if isinstance(report, dict):

        for key in [
            "reports",
            "results",
            "screenshots",
            "images",
            "details",
            "per_image",
            "image_results",
            "per_screenshot"
        ]:

            rows = report.get(key)

            if isinstance(rows, list):

                if rows and isinstance(rows[0], dict):
                    return rows

    raise RuntimeError(
        "Unsupported baseline report structure. "
        f"Available keys: "
        f"{list(report) if isinstance(report, dict) else type(report)}"
    )


def get_filename(row):

    for key in [
        "file",
        "filename",
        "image",
        "screenshot",
        "path"
    ]:

        value = row.get(key)

        if isinstance(value, str):
            return value

    raise RuntimeError(
        f"Filename not found. Keys: {list(row)}"
    )


def get_actual_value(record):

    if not isinstance(record, dict):
        return record

    for key in [
        "actual",
        "extracted",
        "recognized",
        "predicted",
        "actual_value",
        "ocr_value",
        "value"
    ]:

        if key in record:
            return record[key]

    # Never substitute the expected reference.

    raise RuntimeError(
        "Actual extraction value not found. "
        f"Keys: {list(record)}"
    )


def extract_actual_fields(row):

    for key in [
        "actual_fields",
        "extracted_fields",
        "fields",
        "actual",
        "field_results",
        "comparisons"
    ]:

        fields = row.get(key)

        if isinstance(fields, list):

            result = {}

            for item in fields:

                if not isinstance(item, dict):
                    continue

                name = item.get("field")

                if name:

                    result[name] = get_actual_value(
                        item
                    )

            if result:
                return result

        elif isinstance(fields, dict):

            result = {}

            for name, item in fields.items():

                result[name] = get_actual_value(
                    item
                )

            if result:
                return result

    nested = row.get("result")

    if isinstance(nested, dict):
        return extract_actual_fields(nested)

    raise RuntimeError(
        "Actual OCR fields not found. "
        f"Available keys: {list(row)}"
    )


baseline_rows = extract_report_rows(
    baseline_report
)

baseline = {}

for row in baseline_rows:

    filename = get_filename(row)

    fields = extract_actual_fields(row)

    baseline[file_key(filename)] = {
        "file": filename,
        "fields": fields
    }

print("Baseline screenshots:", len(baseline))

if len(baseline) != 6:

    raise RuntimeError(
        "Expected six baseline screenshots "
        "for this development benchmark."
    )

# ============================================================
# 5. LOAD HYBRID CANDIDATE POOL
# ============================================================

hybrid = {}

for row in hybrid_report["hybrid_reports"]:

    key = (
        file_key(row["file"]),
        row["field"]
    )

    hybrid[key] = row["candidates"]

print("Hybrid fields:", len(hybrid))

# ============================================================
# 6. OHLC GEOMETRY
# ============================================================

def valid_geometry(fields):

    o = fields.get("open")
    h = fields.get("high")
    l = fields.get("low")
    c = fields.get("close")

    if h is not None and l is not None:

        if h < l:
            return False

    for value in [o, c]:

        if value is None:
            continue

        if h is not None and value > h:
            return False

        if l is not None and value < l:
            return False

    return True


# ============================================================
# 7. CLOCK AND COUNTDOWN VALIDATION
# ============================================================

def expected_timer(clock, timezone, timeframe):

    if timeframe not in TF_SECONDS:
        return None

    if clock is None or timezone is None:
        return None

    clock = str(clock).strip()
    timezone = str(timezone).strip().upper()

    timezone = timezone.replace("−", "-")

    match = re.fullmatch(
        r"(\d{1,2}):(\d{2}):(\d{2})",
        clock
    )

    if not match:
        return None

    hour, minute, second = map(
        int, match.groups()
    )

    if hour >= 24 or minute >= 60 or second >= 60:
        return None

    offset = 0

    if timezone != "UTC":

        match = re.fullmatch(
            r"UTC([+-])(\d{1,2})(?::(\d{2}))?",
            timezone
        )

        if not match:
            return None

        sign, hours, minutes = match.groups()

        hours = int(hours)
        minutes = int(minutes or 0)

        if hours > 14 or minutes >= 60:
            return None

        if hours == 14 and minutes != 0:
            return None

        offset = hours * 3600 + minutes * 60

        if sign == "-":
            offset = -offset

    local_seconds = (
        hour * 3600
        + minute * 60
        + second
    )

    utc_seconds = (
        local_seconds - offset
    ) % 86400

    duration = TF_SECONDS[timeframe]

    return duration - (
        utc_seconds % duration
    )


def timer_distance(a, b, duration):

    difference = abs(a - b)

    return min(
        difference,
        abs(duration - difference)
    )


# ============================================================
# 8. RECOGNITION EVIDENCE SCORING
# ============================================================

def candidate_evidence(candidate):

    engines = set(
        candidate.get("engines", [])
    )

    score = 0.0

    paddle_confidence = 0.0
    paddle_direct = 0
    template_threshold = 0
    tesseract_support = 0

    clean_paddle_support = set()

    for record in candidate.get("evidence", []):

        engine = record.get("engine")

        evidence = record.get(
            "evidence", {}
        )

        if not isinstance(evidence, dict):
            continue

        if engine == "Tesseract":

            support = evidence.get(
                "support", 0
            )

            if isinstance(support, (int, float)):

                tesseract_support = max(
                    tesseract_support,
                    support
                )

        elif engine == "PaddleOCR":

            paddle_direct = max(
                paddle_direct,
                int(
                    evidence.get(
                        "direct_support", 0
                    ) or 0
                )
            )

            for reading in evidence.get(
                "evidence", []
            ):

                if reading.get("source") != "direct":
                    continue

                crop = str(
                    reading.get("crop", "")
                )

                confidence = float(
                    reading.get("confidence", 0)
                    or 0
                )

                suppressed = any(
                    term in crop
                    for term in [
                        "body_removed",
                        "wick_removed",
                        "combined_removed"
                    ]
                )

                if not suppressed:

                    paddle_confidence = max(
                        paddle_confidence,
                        confidence
                    )

                    if confidence >= MIN_PADDLE_CONFIDENCE:

                        clean_paddle_support.add(crop)

        elif engine == "DigitTemplates":

            template_threshold = max(
                template_threshold,
                int(
                    evidence.get(
                        "threshold_support", 0
                    ) or 0
                )
            )

    # Cap support so repeated correlated crops
    # cannot dominate the decision.

    if "Tesseract" in engines:

        score += 2.0

        score += min(
            tesseract_support, 3
        ) * 0.5

    if "PaddleOCR" in engines:

        if paddle_direct > 0:
            score += 2.0

        if paddle_confidence >= MIN_PADDLE_CONFIDENCE:
            score += 2.0

        score += min(
            len(clean_paddle_support), 3
        ) * 0.5

    if template_threshold > 0:
        score += 2.0

    if len(engines) >= 2:
        score += 1.0

    return {
        "score": score,
        "engines": sorted(engines),
        "tesseract_support": tesseract_support,
        "paddle_direct_support": paddle_direct,
        "paddle_clean_confidence": paddle_confidence,
        "paddle_clean_support": len(
            clean_paddle_support
        ),
        "template_threshold_support": template_threshold
    }


# ============================================================
# 9. BUILD CANDIDATE OPTIONS
# ============================================================

def build_options(
    filename,
    field,
    baseline_value,
    timeframe
):

    options = {}

    key = (
        file_key(filename),
        field
    )

    base = normalize(
        baseline_value,
        field,
        timeframe
    )

    if base is not None:

        options[base] = {
            "value": base,
            "score": 3.0,
            "baseline": True,
            "evidence": None
        }

    for candidate in hybrid.get(key, []):

        value = normalize(
            candidate.get("value"),
            field,
            timeframe
        )

        if value is None:
            continue

        evidence = candidate_evidence(
            candidate
        )

        score = evidence["score"]

        if value in options:

            options[value]["score"] += score

            options[value]["evidence"] = evidence

        else:

            options[value] = {
                "value": value,
                "score": score,
                "baseline": False,
                "evidence": evidence
            }

    return sorted(
        options.values(),
        key=lambda item: item["score"],
        reverse=True
    )


# ============================================================
# 10. OHLC JOINT VALIDATION
# ============================================================

def validate_ohlc(
    filename,
    fields,
    timeframe
):

    options = {}

    for field in OHLC_FIELDS:

        candidates = build_options(
            filename,
            field,
            fields.get(field),
            timeframe
        )

        # Preserve the unresolved option.
        candidates.append({
            "value": None,
            "score": 0.0,
            "baseline": False,
            "evidence": None
        })

        options[field] = candidates

    combinations = []

    for combination in product(
        *[options[field] for field in OHLC_FIELDS]
    ):

        values = {
            field: candidate["value"]
            for field, candidate in zip(
                OHLC_FIELDS,
                combination
            )
        }

        if not valid_geometry(values):
            continue

        score = sum(
            candidate["score"]
            for candidate in combination
        )

        combinations.append({
            "fields": values,
            "score": score
        })

    combinations.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    selected = {}
    decisions = {}

    if not combinations:

        for field in OHLC_FIELDS:

            selected[field] = None

            decisions[field] = {
                "status": "UNRESOLVED",
                "reason": "No valid OHLC combination"
            }

        return selected, decisions

    best = combinations[0]

    for field in OHLC_FIELDS:

        value = best["fields"][field]

        alternatives = [
            item
            for item in combinations
            if item["fields"][field] != value
        ]

        margin = (
            best["score"] - alternatives[0]["score"]
            if alternatives
            else best["score"]
        )

        option = next(
            item
            for item in options[field]
            if item["value"] == value
        )

        evidence = option.get("evidence") or {}

        strong_evidence = (
            evidence.get(
                "paddle_clean_support", 0
            ) >= 2
            or evidence.get(
                "template_threshold_support", 0
            ) >= 2
            or evidence.get(
                "tesseract_support", 0
            ) >= 3
            or len(
                evidence.get("engines", [])
            ) >= 2
        )

        if value is None:

            selected[field] = None
            status = "UNRESOLVED"
            reason = "No reliable complete candidate"

        elif margin < MIN_SCORE_MARGIN:

            selected[field] = None
            status = "UNRESOLVED"
            reason = "Conflicting OHLC candidates"

        elif option["baseline"]:

            selected[field] = value
            status = "BASELINE_RETAINED"
            reason = "Baseline passes geometry and margin"

        elif strong_evidence:

            selected[field] = value
            status = "RECOVERED_PROVISIONAL"
            reason = "Recognition evidence and geometry"

        else:

            selected[field] = None
            status = "UNRESOLVED"
            reason = "Insufficient recognition evidence"

        decisions[field] = {
            "status": status,
            "reason": reason,
            "best_candidate": value,
            "score_margin": margin,
            "evidence": evidence
        }

    return selected, decisions


# ============================================================
# 11. AXIS PRICE VALIDATION
# ============================================================

def validate_axis(
    filename,
    fields,
    timeframe
):

    options = build_options(
        filename,
        "axis_price",
        fields.get("axis_price"),
        timeframe
    )

    toolbar = normalize_price(
        fields.get("toolbar_price")
    )

    if toolbar is None:

        return None, {
            "status": "UNRESOLVED",
            "reason": "Toolbar comparison unavailable"
        }

    tolerance = max(
        MIN_AXIS_TOLERANCE,
        toolbar * AXIS_TOLERANCE_RATIO
    )

    valid = [
        option
        for option in options
        if abs(
            option["value"] - toolbar
        ) <= tolerance
    ]

    if len(valid) == 1:

        option = valid[0]

        return option["value"], {
            "status": (
                "BASELINE_RETAINED"
                if option["baseline"]
                else "RECOVERED_PROVISIONAL"
            ),
            "reason": "Unique recognized candidate near toolbar",
            "toolbar": toolbar,
            "tolerance": tolerance
        }

    return None, {
        "status": "UNRESOLVED",
        "reason": (
            "Conflicting axis candidates"
            if valid
            else "No consistent axis candidate"
        )
    }


# ============================================================
# 12. COUNTDOWN VALIDATION
# ============================================================

def validate_countdown(
    filename,
    fields,
    timeframe
):

    options = build_options(
        filename,
        "countdown",
        fields.get("countdown"),
        timeframe
    )

    expected = expected_timer(
        fields.get("clock"),
        fields.get("timezone"),
        timeframe
    )

    if expected is None:

        return None, {
            "status": "UNRESOLVED",
            "reason": "Clock or timeframe unavailable"
        }

    duration = TF_SECONDS[timeframe]

    valid = []

    for option in options:

        distance = timer_distance(
            option["value"],
            expected,
            duration
        )

        if distance <= TIMER_TOLERANCE_SECONDS:

            valid.append(option)

    if len(valid) == 1:

        option = valid[0]

        return option["value"], {
            "status": (
                "BASELINE_RETAINED"
                if option["baseline"]
                else "RECOVERED_PROVISIONAL"
            ),
            "reason": "Unique recognized timer consistent with clock",
            "clock_derived_seconds": expected
        }

    return None, {
        "status": "UNRESOLVED",
        "reason": (
            "Conflicting countdown candidates"
            if valid
            else "No clock-consistent recognized timer"
        ),
        "clock_derived_seconds": expected
    }


# ============================================================
# 13. EXECUTE VALIDATION
# ============================================================

# Reference answers are not passed into
# the candidate selection functions.

validated = {}

print("\n" + "=" * 75)
print("CANDIDATE VALIDATION")
print("=" * 75)

for key, row in baseline.items():

    filename = row["file"]

    fields = dict(row["fields"])

    timeframe = normalize(
        fields.get("timeframe"),
        "timeframe"
    )

    if timeframe not in TF_SECONDS:

        raise RuntimeError(
            f"Invalid baseline timeframe: {filename}"
        )

    final_fields = dict(fields)
    decisions = {}

    ohlc, ohlc_decisions = validate_ohlc(
        filename,
        fields,
        timeframe
    )

    final_fields.update(ohlc)
    decisions.update(ohlc_decisions)

    axis, axis_decision = validate_axis(
        filename,
        fields,
        timeframe
    )

    final_fields["axis_price"] = axis
    decisions["axis_price"] = axis_decision

    timer, timer_decision = validate_countdown(
        filename,
        fields,
        timeframe
    )

    final_fields["countdown"] = timer
    decisions["countdown"] = timer_decision

    validated[key] = {
        "file": filename,
        "timeframe": timeframe,
        "baseline_fields": fields,
        "selected_fields": final_fields,
        "decisions": decisions,
        "geometry_valid": valid_geometry(
            final_fields
        ),
        "independent_verification": False,
        "model_ready": False
    }

    print("\nSCREENSHOT:", filename)
    print("-" * 75)

    for field in OHLC_FIELDS + [
        "axis_price",
        "countdown"
    ]:

        print(
            f"{field:<12}",
            "| Baseline:", fields.get(field),
            "| Selected:", final_fields.get(field),
            "|", decisions[field]["status"]
        )

# ============================================================
# 14. REFERENCE EVALUATION
# ============================================================

# Selection is finished.
# Reference values are now used for scoring only.

audit = []

print("\n" + "=" * 75)
print("REFERENCE ACCURACY AUDIT")
print("=" * 75)

for reference in reference_report:

    filename = reference["file"]

    key = file_key(filename)

    if key not in validated:

        raise RuntimeError(
            f"Missing validated screenshot: {filename}"
        )

    result = validated[key]

    timeframe = result["timeframe"]

    for item in reference["fields"]:

        field = item["field"]

        # Known visually occluded field.
        # Excluded from benchmark scoring only.

        if (
            "2026-12-05 220511" in filename
            and field == "axis_price"
        ):
            continue

        expected = normalize(
            item["expected"],
            field,
            timeframe
        )

        if expected is None:
            continue

        before = normalize(
            result["baseline_fields"].get(field),
            field,
            timeframe
        )

        after = normalize(
            result["selected_fields"].get(field),
            field,
            timeframe
        )

        baseline_correct = same_value(
            before, expected
        )

        selected_correct = same_value(
            after, expected
        )

        if selected_correct:

            status = "CORRECT"

        elif after is None:

            status = "MISSING"

        else:

            status = "INCORRECT"

        audit.append({
            "file": filename,
            "field": field,
            "expected": expected,
            "baseline": before,
            "selected": after,
            "baseline_correct": baseline_correct,
            "selected_correct": selected_correct,
            "status": status,
            "recovered": (
                not baseline_correct
                and selected_correct
            ),
            "regression": (
                baseline_correct
                and not selected_correct
            )
        })

# ============================================================
# 15. BASELINE CONTRACT CHECK
# ============================================================

total = len(audit)

baseline_correct = sum(
    item["baseline_correct"]
    for item in audit
)

if total != 59 or baseline_correct != 48:

    raise RuntimeError(
        "Baseline benchmark mismatch. "
        f"Expected 48/59; obtained "
        f"{baseline_correct}/{total}. "
        "Check the baseline report structure "
        "before interpreting the results."
    )

# ============================================================
# 16. METRICS
# ============================================================

correct = sum(
    item["selected_correct"]
    for item in audit
)

missing = sum(
    item["status"] == "MISSING"
    for item in audit
)

incorrect = sum(
    item["status"] == "INCORRECT"
    for item in audit
)

recovered = sum(
    item["recovered"]
    for item in audit
)

regressions = sum(
    item["regression"]
    for item in audit
)

recognized = correct + incorrect

accuracy = correct / total * 100

coverage = recognized / total * 100

recognized_accuracy = (
    correct / recognized * 100
    if recognized
    else 0
)

ohlc_audit = [
    item
    for item in audit
    if item["field"] in OHLC_FIELDS
]

ohlc_correct = sum(
    item["selected_correct"]
    for item in ohlc_audit
)

ohlc_accuracy = (
    ohlc_correct / len(ohlc_audit) * 100
    if ohlc_audit
    else 0
)

elapsed = round(
    time.perf_counter() - started,
    2
)

# ============================================================
# 17. FIELD-WISE ACCURACY
# ============================================================

print("\n--- FIELD-WISE ACCURACY ---")

field_summary = {}

for field in sorted({
    item["field"] for item in audit
}):

    rows = [
        item
        for item in audit
        if item["field"] == field
    ]

    before = sum(
        item["baseline_correct"]
        for item in rows
    )

    after = sum(
        item["selected_correct"]
        for item in rows
    )

    field_summary[field] = {
        "baseline_correct": before,
        "selected_correct": after,
        "total": len(rows)
    }

    print(
        f"{field:<15}",
        f"| Baseline: {before}/{len(rows)}",
        f"| Selected: {after}/{len(rows)}"
    )

# ============================================================
# 18. FINAL SUMMARY
# ============================================================

summary = {
    "evaluated_fields": total,
    "baseline_correct": baseline_correct,
    "selected_correct": correct,
    "incorrect": incorrect,
    "missing": missing,
    "recovered": recovered,
    "regressions": regressions,
    "baseline_accuracy": round(
        baseline_correct / total * 100, 2
    ),
    "validation_replay_accuracy": round(
        accuracy, 2
    ),
    "coverage": round(coverage, 2),
    "recognized_accuracy": round(
        recognized_accuracy, 2
    ),
    "ohlc_correct": ohlc_correct,
    "ohlc_total": len(ohlc_audit),
    "ohlc_accuracy": round(
        ohlc_accuracy, 2
    ),
    "processing_seconds": elapsed,
    "reference_used_for_selection": False,
    "original_ocr_modified": False,
    "ml_dl_modified": False,
    "strategies_modified": False,
    "production_candidates_promoted": False,
    "independent_validation": False,
    "model_ready": False
}

print("\n" + "=" * 75)
print("STAGE 4A — FINAL SUMMARY")
print("=" * 75)

print("Evaluated fields:", total)

print(
    "Baseline correct:",
    f"{baseline_correct}/{total}"
)

print(
    "Selected correct:",
    f"{correct}/{total}"
)

print("Incorrect fields:", incorrect)
print("Missing fields:", missing)
print("Recovered fields:", recovered)
print("Regressions:", regressions)

print(
    "Baseline accuracy:",
    f"{summary['baseline_accuracy']:.2f}%"
)

print(
    "Validation replay accuracy:",
    f"{accuracy:.2f}%"
)

print("Coverage:", f"{coverage:.2f}%")

print(
    "Recognized accuracy:",
    f"{recognized_accuracy:.2f}%"
)

print(
    "OHLC accuracy:",
    f"{ohlc_correct}/{len(ohlc_audit)}",
    f"({ohlc_accuracy:.2f}%)"
)

print("Processing seconds:", elapsed)

print("\n--- UNRESOLVED OR INCORRECT FIELDS ---")

for item in audit:

    if not item["selected_correct"]:

        print(
            item["file"],
            "|", item["field"],
            "| Expected:", item["expected"],
            "| Selected:", item["selected"],
            "|", item["status"]
        )

print("\n--- REGRESSIONS ---")

for item in audit:

    if item["regression"]:

        print(
            item["file"],
            "|", item["field"],
            "| Previous:", item["baseline"],
            "| Selected:", item["selected"]
        )

if regressions == 0:
    print("No regressions")

print("-" * 75)

print("Reference answers used for selection: NO")
print("Original OCR modified: NO")
print("ML/DL modified: NO")
print("Strategies modified: NO")
print("Production candidates promoted: NO")
print("Independent validation: NO")
print("Model ready: NO")

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:

    json.dump({
        "stage": "4A",
        "summary": summary,
        "field_summary": field_summary,
        "validated_screenshots": list(
            validated.values()
        ),
        "audit": audit
    }, f, indent=2, default=str)

print("\nReport:", OUTPUT_PATH)
print("=" * 75)