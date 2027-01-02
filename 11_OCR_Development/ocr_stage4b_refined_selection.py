# ============================================================
# STAGE 4B.2 — REFINED OHLC CANDIDATE SELECTION
# ============================================================

import json
import re
import time

from pathlib import Path
from decimal import Decimal
from itertools import product
from collections import defaultdict, Counter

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

OUTPUT_PATH = (
    OUTPUT_DIR / "Stage4B_Refined_Report.json"
)

INSTRUMENT = "BTCUSD"
PRICE_TYPE = "Traded Price"

TICK_SIZE = Decimal("0.5")

TICK_SOURCE = (
    "https://prod-mobile-india.delta.exchange/contracts"
)

OHLC_FIELDS = ["open", "high", "low", "close"]

MIN_PADDLE_CONFIDENCE = 0.90
MIN_CLEAN_POSITIONS = 2
MIN_TESSERACT_SUPPORT = 3
MIN_SCORE_MARGIN = 2.0

MAX_COMBINATIONS = 200000

started = time.perf_counter()

print("=" * 75)
print("STAGE 4B.2 — REFINED CANDIDATE SELECTION")
print("=" * 75)

print("Instrument:", INSTRUMENT)
print("Price type:", PRICE_TYPE)
print("Verified tick size:", TICK_SIZE)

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

    return re.sub(
        r"\(\d+\)$",
        "",
        Path(str(filename)).stem
    ).strip().lower()


def parse_price(value):

    if value is None or isinstance(value, bool):
        return None

    try:

        value = Decimal(
            str(value).replace(",", "").strip()
        )

        if value.is_finite() and value > 0:
            return value

    except Exception:
        pass

    return None


def valid_tick(value):

    value = parse_price(value)

    if value is None:
        return False

    return value % TICK_SIZE == 0


def same_price(a, b):

    a = parse_price(a)
    b = parse_price(b)

    return (
        a is not None
        and b is not None
        and a == b
    )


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
# 4. INDEX HYBRID CANDIDATES
# ============================================================

hybrid = {
    (
        file_key(item["file"]),
        item["field"]
    ): item["candidates"]
    for item in stage3c["hybrid_reports"]
}

print("Hybrid fields:", len(hybrid))

# ============================================================
# 5. CLEAN RECOGNITION EVIDENCE
# ============================================================

def inspect_evidence(candidate):

    engines = set()

    tesseract_support = 0
    template_support = 0

    clean_crops = set()
    clean_positions = set()

    strong_crops = set()
    strong_positions = set()

    suppressed_crops = set()

    max_confidence = 0.0

    for record in candidate.get("evidence", []):

        engine = record.get("engine")
        evidence = record.get("evidence", {})

        if not isinstance(evidence, dict):
            continue

        engines.add(engine)

        if engine == "Tesseract":

            support = evidence.get("support", 0)

            if isinstance(support, (int, float)):

                tesseract_support = max(
                    tesseract_support,
                    support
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

        elif engine == "PaddleOCR":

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
                    word in crop
                    for word in [
                        "body_removed",
                        "wick_removed",
                        "combined_removed"
                    ]
                )

                if suppressed:

                    suppressed_crops.add(crop)
                    continue

                match = re.search(
                    r"_crop_(\d+)", crop
                )

                position = (
                    match.group(1)
                    if match
                    else crop
                )

                clean_crops.add(crop)
                clean_positions.add(position)

                max_confidence = max(
                    max_confidence,
                    confidence
                )

                if confidence >= MIN_PADDLE_CONFIDENCE:

                    strong_crops.add(crop)
                    strong_positions.add(position)

    return {
        "engines": sorted(
            engine
            for engine in engines
            if engine
        ),
        "tesseract_support": tesseract_support,
        "template_support": template_support,
        "clean_crops": len(clean_crops),
        "clean_positions": len(clean_positions),
        "strong_crops": len(strong_crops),
        "strong_positions": len(strong_positions),
        "suppressed_crops": len(suppressed_crops),
        "max_clean_confidence": max_confidence
    }


# ============================================================
# 6. REFINED EVIDENCE SCORING
# ============================================================

def score_evidence(evidence):

    score = 0.0

    tesseract = evidence["tesseract_support"]
    templates = evidence["template_support"]

    clean_positions = evidence["clean_positions"]
    strong_positions = evidence["strong_positions"]

    clean_crops = evidence["clean_crops"]
    strong_crops = evidence["strong_crops"]

    # Tesseract evidence.
    # Repeated preprocessing support is capped.

    if tesseract > 0:

        score += 1.0

        score += min(
            tesseract, 5
        ) * 0.5

    # Prioritize recognition across crop positions.

    if clean_positions > 0:

        score += min(
            clean_positions, 4
        ) * 1.5

        score += min(
            strong_positions, 4
        ) * 1.0

        score += min(
            clean_crops, 5
        ) * 0.5

        score += min(
            strong_crops, 5
        ) * 0.5

    # Suppressed crops provide limited support.

    if evidence["suppressed_crops"] > 0:

        score += 0.25

    # Template evidence remains provisional.

    if templates > 0:

        score += min(
            templates, 3
        ) * 0.5

    # Reward agreement only when useful evidence
    # is present from multiple recognition methods.

    if tesseract > 0 and clean_positions > 0:

        score += 1.0

    return round(score, 4)


def strong_evidence(evidence):

    return (
        evidence["tesseract_support"]
        >= MIN_TESSERACT_SUPPORT

        or (

            evidence["clean_positions"]
            >= MIN_CLEAN_POSITIONS

            and evidence["strong_positions"]
            >= MIN_CLEAN_POSITIONS
        )

        or (

            evidence["tesseract_support"] > 0

            and evidence["strong_positions"] > 0
        )
    )


# ============================================================
# 7. BUILD OHLC OPTIONS
# ============================================================

rejected_candidates = []

def build_options(
    filename,
    field,
    baseline_value
):

    key = (
        file_key(filename),
        field
    )

    raw_candidates = hybrid.get(key, [])

    options = {}

    baseline = parse_price(baseline_value)

    # Retain the baseline as an available candidate,
    # but do not give it an additive scoring bonus.

    if baseline is not None:

        if valid_tick(baseline):

            options[baseline] = {
                "value": baseline,
                "score": 3.0,
                "baseline": True,
                "eligible": True,
                "evidence": {}
            }

        else:

            rejected_candidates.append({
                "file": filename,
                "field": field,
                "value": str(baseline),
                "source": "baseline",
                "reason": "INVALID_TICK_SIZE"
            })

    for candidate in raw_candidates:

        value = parse_price(
            candidate.get("value")
        )

        if value is None:
            continue

        if not valid_tick(value):

            rejected_candidates.append({
                "file": filename,
                "field": field,
                "value": str(value),
                "source": "hybrid",
                "reason": "INVALID_TICK_SIZE"
            })

            continue

        evidence = inspect_evidence(candidate)

        score = score_evidence(evidence)

        is_baseline = value == baseline

        eligible = (
            is_baseline
            or strong_evidence(evidence)
        )

        options[value] = {
            "value": value,
            "score": score,
            "baseline": is_baseline,
            "eligible": eligible,
            "evidence": evidence
        }

    # Keep weak candidates for ambiguity detection.
    # They cannot be promoted without enough evidence.

    result = list(options.values())

    result.append({
        "value": None,
        "score": 0.0,
        "baseline": False,
        "eligible": False,
        "evidence": {}
    })

    return sorted(
        result,
        key=lambda item: item["score"],
        reverse=True
    )


# ============================================================
# 8. JOINT OHLC COMBINATION SEARCH
# ============================================================

def select_ohlc(filename, baseline_fields):

    options = {
        field: build_options(
            filename,
            field,
            baseline_fields.get(field)
        )
        for field in OHLC_FIELDS
    }

    combination_count = 1

    for field in OHLC_FIELDS:

        combination_count *= len(
            options[field]
        )

    if combination_count > MAX_COMBINATIONS:

        raise RuntimeError(
            "Candidate combination limit exceeded: "
            f"{combination_count}"
        )

    combinations = []

    for combination in product(
        *[
            options[field]
            for field in OHLC_FIELDS
        ]
    ):

        values = {
            field: item["value"]
            for field, item in zip(
                OHLC_FIELDS,
                combination
            )
        }

        if not valid_geometry(values):
            continue

        score = sum(
            item["score"]
            for item in combination
        )

        combinations.append({
            "fields": values,
            "score": round(score, 4)
        })

    combinations.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    if not combinations:

        return (
            {
                field: None
                for field in OHLC_FIELDS
            },
            {
                field: {
                    "status": "UNRESOLVED",
                    "reason": "NO_VALID_COMBINATION"
                }
                for field in OHLC_FIELDS
            },
            {}
        )

    best = combinations[0]

    selected = {}
    decisions = {}

    for field in OHLC_FIELDS:

        value = best["fields"][field]

        alternatives = [
            item
            for item in combinations
            if item["fields"][field] != value
        ]

        alternative_score = (
            alternatives[0]["score"]
            if alternatives
            else 0.0
        )

        margin = round(
            best["score"] - alternative_score,
            4
        )

        option = next(
            item
            for item in options[field]
            if item["value"] == value
        )

        if value is None:

            selected[field] = None

            status = "UNRESOLVED"
            reason = "NO_COMPLETE_CANDIDATE"

        elif margin < MIN_SCORE_MARGIN:

            selected[field] = None

            status = "UNRESOLVED"
            reason = "AMBIGUOUS_COMBINATION"

        elif not option["eligible"]:

            selected[field] = None

            status = "UNRESOLVED"
            reason = "INSUFFICIENT_EVIDENCE"

        else:

            selected[field] = float(value)

            status = (
                "BASELINE_RETAINED"
                if option["baseline"]
                else "RECOVERED_PROVISIONAL"
            )

            reason = (
                "TICK_GEOMETRY_AND_EVIDENCE"
            )

        decisions[field] = {
            "status": status,
            "reason": reason,
            "best_candidate": (
                float(value)
                if value is not None
                else None
            ),
            "candidate_score": option["score"],
            "score_margin": margin,
            "evidence": option["evidence"]
        }

    diagnostics = {
        "combinations_tested": combination_count,
        "valid_combinations": len(combinations),
        "best_score": best["score"],
        "top_combinations": combinations[:10],
        "candidate_options": options
    }

    return selected, decisions, diagnostics


# ============================================================
# 9. EXECUTE REFINED SELECTION
# ============================================================

# Expected reference values are not used here.

validated = {}

print("\n" + "=" * 75)
print("REFINED OHLC SELECTION")
print("=" * 75)

for screenshot in stage4a["validated_screenshots"]:

    filename = screenshot["file"]

    baseline_fields = dict(
        screenshot["baseline_fields"]
    )

    previous_fields = dict(
        screenshot["selected_fields"]
    )

    selected, decisions, diagnostics = (
        select_ohlc(
            filename,
            baseline_fields
        )
    )

    final_fields = dict(previous_fields)
    final_fields.update(selected)

    geometry_fields = {
        field: parse_price(
            final_fields.get(field)
        )
        for field in OHLC_FIELDS
    }

    geometry_ok = valid_geometry(
        geometry_fields
    )

    if not geometry_ok:

        raise RuntimeError(
            f"Invalid selected OHLC: {filename}"
        )

    validated[file_key(filename)] = {
        "file": filename,
        "timeframe": screenshot["timeframe"],
        "baseline_fields": baseline_fields,
        "stage4a_fields": previous_fields,
        "selected_fields": final_fields,
        "decisions": decisions,
        "diagnostics": diagnostics,
        "geometry_valid": geometry_ok,
        "independent_verification": False,
        "model_ready": False
    }

    print("\nSCREENSHOT:", filename)
    print("-" * 75)

    for field in OHLC_FIELDS:

        decision = decisions[field]

        print(
            f"{field:<8}",
            "| Previous:", previous_fields.get(field),
            "| Selected:", selected[field],
            "| Margin:", decision["score_margin"],
            "|", decision["status"]
        )

    print(
        "Combinations:",
        diagnostics["combinations_tested"]
    )

    print(
        "Valid combinations:",
        diagnostics["valid_combinations"]
    )

    print("Geometry valid:", geometry_ok)

# ============================================================
# 10. REFERENCE EVALUATION
# ============================================================

# Candidate selection is complete.
# References are used only for evaluation.

audit = []

for previous in stage4a["audit"]:

    filename = previous["file"]
    field = previous["field"]

    result = validated[
        file_key(filename)
    ]

    expected = previous["expected"]

    before = previous["selected"]

    after = result[
        "selected_fields"
    ].get(field)

    if field in OHLC_FIELDS:

        correct = same_price(
            after, expected
        )

    else:

        correct = (
            after is not None
            and after == expected
        )

    if correct:
        status = "CORRECT"

    elif after is None:
        status = "MISSING"

    else:
        status = "INCORRECT"

    audit.append({
        "file": filename,
        "field": field,
        "expected": expected,
        "stage4a_selected": before,
        "selected": after,
        "stage4a_correct": previous[
            "selected_correct"
        ],
        "selected_correct": correct,
        "status": status,
        "recovered": (
            correct
            and not previous["selected_correct"]
        ),
        "regression": (
            previous["selected_correct"]
            and not correct
        )
    })

# ============================================================
# 11. BENCHMARK CONTRACT
# ============================================================

total = len(audit)

previous_correct = sum(
    item["stage4a_correct"]
    for item in audit
)

if total != 59 or previous_correct != 56:

    raise RuntimeError(
        "Stage 4A benchmark mismatch: "
        f"{previous_correct}/{total}"
    )

# ============================================================
# 12. CALCULATE ACCURACY
# ============================================================

correct = sum(
    item["selected_correct"]
    for item in audit
)

incorrect = sum(
    item["status"] == "INCORRECT"
    for item in audit
)

missing = sum(
    item["status"] == "MISSING"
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
    else 0.0
)

ohlc_rows = [
    item
    for item in audit
    if item["field"] in OHLC_FIELDS
]

ohlc_correct = sum(
    item["selected_correct"]
    for item in ohlc_rows
)

ohlc_accuracy = (
    ohlc_correct / len(ohlc_rows) * 100
)

# ============================================================
# 13. FIELD-WISE ACCURACY
# ============================================================

field_summary = {}

print("\n" + "=" * 75)
print("FIELD-WISE ACCURACY")
print("=" * 75)

for field in sorted({
    item["field"]
    for item in audit
}):

    rows = [
        item
        for item in audit
        if item["field"] == field
    ]

    before = sum(
        item["stage4a_correct"]
        for item in rows
    )

    after = sum(
        item["selected_correct"]
        for item in rows
    )

    field_summary[field] = {
        "stage4a_correct": before,
        "selected_correct": after,
        "total": len(rows)
    }

    print(
        f"{field:<15}",
        f"| Stage 4A: {before}/{len(rows)}",
        f"| Refined: {after}/{len(rows)}"
    )

# ============================================================
# 14. TICK SIZE REJECTIONS
# ============================================================

print("\n--- INVALID TICK SIZE REJECTIONS ---")

for item in rejected_candidates:

    print(
        item["file"],
        "|", item["field"],
        "|", item["value"],
        "|", item["source"]
    )

if not rejected_candidates:
    print("No invalid tick candidates")

# ============================================================
# 15. FINAL SUMMARY
# ============================================================

elapsed = round(
    time.perf_counter() - started,
    2
)

summary = {
    "instrument": INSTRUMENT,
    "price_type": PRICE_TYPE,
    "tick_size": str(TICK_SIZE),
    "tick_size_source": TICK_SOURCE,
    "evaluated_fields": total,
    "stage4a_correct": previous_correct,
    "selected_correct": correct,
    "incorrect": incorrect,
    "missing": missing,
    "recovered": recovered,
    "regressions": regressions,
    "validation_replay_accuracy": round(
        accuracy, 2
    ),
    "coverage": round(
        coverage, 2
    ),
    "recognized_accuracy": round(
        recognized_accuracy, 2
    ),
    "ohlc_correct": ohlc_correct,
    "ohlc_total": len(ohlc_rows),
    "ohlc_accuracy": round(
        ohlc_accuracy, 2
    ),
    "invalid_tick_records": len(
        rejected_candidates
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
print("STAGE 4B.2 — FINAL SUMMARY")
print("=" * 75)

print("Evaluated fields:", total)

print(
    "Stage 4A correct:",
    f"{previous_correct}/{total}"
)

print(
    "Refined correct:",
    f"{correct}/{total}"
)

print("Incorrect fields:", incorrect)
print("Missing fields:", missing)
print("Newly recovered fields:", recovered)
print("Regressions:", regressions)

print(
    "Validation replay accuracy:",
    f"{accuracy:.2f}%"
)

print(
    "Coverage:",
    f"{coverage:.2f}%"
)

print(
    "Recognized accuracy:",
    f"{recognized_accuracy:.2f}%"
)

print(
    "OHLC accuracy:",
    f"{ohlc_correct}/{len(ohlc_rows)}",
    f"({ohlc_accuracy:.2f}%)"
)

print(
    "Invalid tick records:",
    len(rejected_candidates)
)

print("Processing seconds:", elapsed)

print("\n--- REMAINING FAILURES ---")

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
            "| Previous:", item["stage4a_selected"],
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

# ============================================================
# 16. SAVE COMPLETE REPORT
# ============================================================

with open(
    OUTPUT_PATH,
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "stage": "4B.2",
        "summary": summary,
        "field_summary": field_summary,
        "validated_screenshots": list(
            validated.values()
        ),
        "rejected_candidates": rejected_candidates,
        "audit": audit
    }, f, indent=2, default=str)

print("\nReport:", OUTPUT_PATH)
print("=" * 75)