# ============================================================
# STAGE 4B — CANDIDATE SELECTION AUDIT
# ============================================================

import json
import re
import time

from pathlib import Path
from decimal import Decimal
from collections import Counter

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path.cwd()

STAGE4A_PATH = (
    ROOT / "OCR_Stage4A_Validation" / "Stage4A_Report.json"
)

STAGE3C_PATH = (
    ROOT / "OCR_Stage3C_Hybrid" / "Stage3C_Report.json"
)

OUTPUT_DIR = ROOT / "OCR_Stage4B_Selection"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "Stage4B_Audit.json"

OHLC_FIELDS = ["open", "high", "low", "close"]

started = time.perf_counter()

print("=" * 75)
print("STAGE 4B — CANDIDATE SELECTION AUDIT")
print("=" * 75)

# ============================================================
# 2. LOAD REPORTS
# ============================================================

def load_json(path):

    if not path.exists():
        raise FileNotFoundError(path)

    with open(path, encoding="utf-8") as f:
        return json.load(f)


stage4a = load_json(STAGE4A_PATH)
stage3c = load_json(STAGE3C_PATH)

print("\nStage 4A report: LOADED")
print("Stage 3C report: LOADED")

# ============================================================
# 3. GENERAL HELPERS
# ============================================================

def file_key(filename):

    stem = Path(str(filename)).stem

    return re.sub(
        r"\(\d+\)$", "", stem
    ).strip().lower()


def price(value):

    if value is None:
        return None

    try:

        value = Decimal(
            str(value).replace(",", "")
        )

        if value.is_finite() and value > 0:
            return value

    except Exception:
        pass

    return None


def same_price(a, b):

    a = price(a)
    b = price(b)

    return (
        a is not None
        and b is not None
        and a == b
    )


# ============================================================
# 4. INDEX EXISTING RESULTS
# ============================================================

screenshots = {
    file_key(item["file"]): item
    for item in stage4a["validated_screenshots"]
}

hybrid = {
    (
        file_key(item["file"]),
        item["field"]
    ): item["candidates"]
    for item in stage3c["hybrid_reports"]
}

failures = [
    item
    for item in stage4a["audit"]
    if not item["selected_correct"]
]

print("Screenshots:", len(screenshots))
print("Hybrid fields:", len(hybrid))
print("Remaining failures:", len(failures))

# ============================================================
# 5. PRICE PRECISION AUDIT
# ============================================================

# These increments are diagnostic hypotheses.
# They are NOT confirmed exchange tick sizes.

TEST_INCREMENTS = [
    Decimal("0.01"),
    Decimal("0.1"),
    Decimal("0.5"),
    Decimal("1.0")
]


def increment_valid(value, increment):

    value = price(value)

    if value is None:
        return False

    return value % increment == 0


print("\n" + "=" * 75)
print("PRICE INCREMENT AUDIT")
print("=" * 75)

observed_prices = []

for screenshot in screenshots.values():

    for field in OHLC_FIELDS:

        value = price(
            screenshot["selected_fields"].get(field)
        )

        if value is not None:

            observed_prices.append({
                "file": screenshot["file"],
                "field": field,
                "value": value
            })

increment_results = []

for increment in TEST_INCREMENTS:

    aligned = [
        item
        for item in observed_prices
        if increment_valid(
            item["value"], increment
        )
    ]

    rejected = [
        item
        for item in observed_prices
        if not increment_valid(
            item["value"], increment
        )
    ]

    result = {
        "increment": str(increment),
        "aligned": len(aligned),
        "total": len(observed_prices),
        "rejected": rejected
    }

    increment_results.append(result)

    print(
        "Increment:", increment,
        "| Aligned:",
        f"{len(aligned)}/{len(observed_prices)}"
    )

    for item in rejected:

        print(
            "  Rejected:",
            item["file"],
            "|", item["field"],
            "|", item["value"]
        )

# ============================================================
# 6. OHLC GEOMETRY AUDIT
# ============================================================

def geometry_violations(fields):

    values = {
        field: price(fields.get(field))
        for field in OHLC_FIELDS
    }

    o = values["open"]
    h = values["high"]
    l = values["low"]
    c = values["close"]

    violations = []

    if h is not None and l is not None:

        if h < l:
            violations.append("HIGH_BELOW_LOW")

    if o is not None and h is not None:

        if o > h:
            violations.append("OPEN_ABOVE_HIGH")

    if o is not None and l is not None:

        if o < l:
            violations.append("OPEN_BELOW_LOW")

    if c is not None and h is not None:

        if c > h:
            violations.append("CLOSE_ABOVE_HIGH")

    if c is not None and l is not None:

        if c < l:
            violations.append("CLOSE_BELOW_LOW")

    return violations


# ============================================================
# 7. RECOGNITION EVIDENCE AUDIT
# ============================================================

def inspect_evidence(candidate):

    engines = set()

    paddle_direct = set()
    paddle_clean = set()
    paddle_suppressed = set()

    paddle_confidences = []

    tesseract_support = 0
    template_support = 0

    raw_readings = []

    for record in candidate.get("evidence", []):

        engine = record.get("engine")

        engines.add(engine)

        evidence = record.get("evidence", {})

        if not isinstance(evidence, dict):
            continue

        if engine == "Tesseract":

            support = evidence.get("support", 0)

            if isinstance(support, (int, float)):

                tesseract_support = max(
                    tesseract_support,
                    support
                )

        elif engine == "PaddleOCR":

            for reading in evidence.get(
                "evidence", []
            ):

                crop = str(
                    reading.get("crop", "")
                )

                source = reading.get("source")

                confidence = float(
                    reading.get("confidence", 0)
                    or 0
                )

                raw_readings.append({
                    "crop": crop,
                    "raw": reading.get("raw"),
                    "confidence": confidence,
                    "source": source
                })

                if source != "direct":
                    continue

                paddle_direct.add(crop)

                suppressed = any(
                    term in crop
                    for term in [
                        "body_removed",
                        "wick_removed",
                        "combined_removed"
                    ]
                )

                if suppressed:

                    paddle_suppressed.add(crop)

                else:

                    paddle_clean.add(crop)

                    paddle_confidences.append(
                        confidence
                    )

        elif engine == "DigitTemplates":

            template_support = max(
                template_support,
                int(
                    evidence.get(
                        "threshold_support", 0
                    ) or 0
                )
            )

    # Count distinct crop positions separately
    # from preprocessing variants.

    crop_positions = set()

    for crop in paddle_clean:

        match = re.search(
            r"_crop_(\d+)", crop
        )

        if match:

            crop_positions.add(
                match.group(1)
            )

        else:

            crop_positions.add(crop)

    return {
        "engines": sorted(
            engine
            for engine in engines
            if engine
        ),
        "tesseract_support": tesseract_support,
        "paddle_direct_support": len(
            paddle_direct
        ),
        "paddle_clean_support": len(
            paddle_clean
        ),
        "paddle_clean_positions": len(
            crop_positions
        ),
        "paddle_suppressed_support": len(
            paddle_suppressed
        ),
        "paddle_clean_max_confidence": max(
            paddle_confidences,
            default=0
        ),
        "template_support": template_support,
        "raw_readings": raw_readings
    }


# ============================================================
# 8. AUDIT EVERY OHLC CANDIDATE
# ============================================================

candidate_audit = []

print("\n" + "=" * 75)
print("OHLC CANDIDATE AUDIT")
print("=" * 75)

for key, screenshot in screenshots.items():

    filename = screenshot["file"]

    selected_fields = screenshot[
        "selected_fields"
    ]

    baseline_fields = screenshot[
        "baseline_fields"
    ]

    for field in OHLC_FIELDS:

        candidates = hybrid.get(
            (key, field), []
        )

        if not candidates:
            continue

        print("\nSCREENSHOT:", filename)
        print("FIELD:", field.upper())
        print(
            "Baseline:",
            baseline_fields.get(field)
        )
        print(
            "Selected:",
            selected_fields.get(field)
        )

        decision = screenshot[
            "decisions"
        ].get(field, {})

        print(
            "Stage 4A status:",
            decision.get("status")
        )

        print(
            "Stage 4A reason:",
            decision.get("reason")
        )

        print(
            "Best candidate:",
            decision.get("best_candidate")
        )

        print(
            "Score margin:",
            decision.get("score_margin")
        )

        for candidate in candidates:

            value = price(
                candidate.get("value")
            )

            if value is None:
                continue

            trial = dict(selected_fields)
            trial[field] = value

            violations = geometry_violations(
                trial
            )

            evidence = inspect_evidence(
                candidate
            )

            increments = {
                str(increment): increment_valid(
                    value, increment
                )
                for increment in TEST_INCREMENTS
            }

            result = {
                "file": filename,
                "field": field,
                "value": str(value),
                "baseline_match": same_price(
                    value,
                    baseline_fields.get(field)
                ),
                "selected_match": same_price(
                    value,
                    selected_fields.get(field)
                ),
                "geometry_valid": not violations,
                "geometry_violations": violations,
                "increment_alignment": increments,
                "recognition_evidence": evidence
            }

            candidate_audit.append(result)

            print(
                "Candidate:", value,
                "| Geometry:", not violations,
                "| Engines:", evidence["engines"],
                "| Tesseract:",
                evidence["tesseract_support"],
                "| Paddle clean:",
                evidence["paddle_clean_support"],
                "| Crop positions:",
                evidence["paddle_clean_positions"],
                "| Confidence:",
                round(
                    evidence[
                        "paddle_clean_max_confidence"
                    ], 4
                )
            )

            if violations:

                print(
                    "  Violations:", violations
                )

# ============================================================
# 9. AUDIT REMAINING FAILURES
# ============================================================

# Reference answers are used only for diagnostic
# evaluation, not for candidate selection.

failure_audit = []

print("\n" + "=" * 75)
print("REMAINING FAILURE DIAGNOSIS")
print("=" * 75)

for failure in failures:

    filename = failure["file"]
    field = failure["field"]

    key = file_key(filename)

    screenshot = screenshots[key]

    decision = screenshot[
        "decisions"
    ].get(field, {})

    candidates = [
        item
        for item in candidate_audit
        if file_key(item["file"]) == key
        and item["field"] == field
    ]

    correct_candidates = [
        item
        for item in candidates
        if same_price(
            item["value"],
            failure["expected"]
        )
    ]

    if not correct_candidates:

        diagnosis = "RECOGNITION_FAILURE"

    elif not any(
        item["geometry_valid"]
        for item in correct_candidates
    ):

        diagnosis = "GEOMETRY_CONFLICT"

    else:

        diagnosis = "SELECTION_FAILURE"

    print("\nSCREENSHOT:", filename)
    print("FIELD:", field.upper())
    print("Expected:", failure["expected"])
    print("Selected:", failure["selected"])
    print("Diagnosis:", diagnosis)
    print("Stage 4A decision:", decision)

    for candidate in correct_candidates:

        print(
            "Correct candidate:",
            candidate["value"]
        )

        print(
            "Geometry valid:",
            candidate["geometry_valid"]
        )

        print(
            "Increment alignment:",
            candidate["increment_alignment"]
        )

        print(
            "Recognition evidence:",
            candidate["recognition_evidence"]
        )

    failure_audit.append({
        "file": filename,
        "field": field,
        "expected": failure["expected"],
        "selected": failure["selected"],
        "diagnosis": diagnosis,
        "stage4a_decision": decision,
        "correct_candidates": correct_candidates,
        "all_candidates": candidates
    })

# ============================================================
# 10. FINAL SUMMARY
# ============================================================

diagnoses = Counter(
    item["diagnosis"]
    for item in failure_audit
)

elapsed = round(
    time.perf_counter() - started, 2
)

summary = {
    "screenshots": len(screenshots),
    "remaining_failures": len(failures),
    "recognition_failures": diagnoses[
        "RECOGNITION_FAILURE"
    ],
    "selection_failures": diagnoses[
        "SELECTION_FAILURE"
    ],
    "geometry_conflicts": diagnoses[
        "GEOMETRY_CONFLICT"
    ],
    "ohlc_candidates_audited": len(
        candidate_audit
    ),
    "stage4a_correct_fields": stage4a[
        "summary"
    ]["selected_correct"],
    "stage4a_accuracy": stage4a[
        "summary"
    ]["validation_replay_accuracy"],
    "processing_seconds": elapsed,
    "exchange_tick_size_verified": False,
    "selection_policy_modified": False,
    "original_ocr_modified": False,
    "ml_dl_modified": False,
    "strategies_modified": False,
    "independent_validation": False,
    "model_ready": False
}

print("\n" + "=" * 75)
print("STAGE 4B — AUDIT SUMMARY")
print("=" * 75)

for name, value in summary.items():

    print(f"{name:<35}: {value}")

with open(
    OUTPUT_PATH,
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "stage": "4B_AUDIT",
        "summary": summary,
        "increment_results": increment_results,
        "candidate_audit": candidate_audit,
        "failure_audit": failure_audit
    }, f, indent=2, default=str)

print("\nReport:", OUTPUT_PATH)
print("=" * 75)