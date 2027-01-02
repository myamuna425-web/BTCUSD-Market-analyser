
# ============================================================
# BTCUSD HYBRID OCR — PHASE 4C
# Unified candidate recovery engine
# ============================================================
# Original OCR preserved
# Previous phases preserved
# Existing template library reused
# No hardcoded reference prices
# No ML/DL modifications
# ============================================================

import argparse
import copy
import json
import time
from pathlib import Path
from collections import defaultdict

import numpy as np

import hybrid_ocr_phase1 as phase1
import hybrid_ocr_phase2 as phase2
import hybrid_ocr_phase4a as phase4a
import hybrid_ocr_phase4b as phase4b


MODULE_VERSION = "3.1.4-PHASE4C"

ROOT = Path(__file__).resolve().parent

OUTPUT_DIR = ROOT / "OCR_Phase4C_Diagnostics"

TEMPLATE_PATH = (
    ROOT
    / "OCR_Phase4B_Diagnostics"
    / "OCR_Digit_Templates.npz"
)

FIELDS = (
    "open",
    "high",
    "low",
    "close"
)

REQUIRED_TIMEFRAMES = {
    "15M",
    "1H",
    "4H"
}

# Experimental thresholds.
# These are not independently calibrated.

MIN_TEMPLATE_SIMILARITY = 0.94

MIN_TEMPLATE_MARGIN = 0.01

MIN_TEMPLATE_METHODS = 2

PRICE_TOLERANCE = 0.01


# ============================================================
# 1. LOAD EXISTING TEMPLATE LIBRARY
# ============================================================

def load_templates():

    if not TEMPLATE_PATH.exists():

        raise FileNotFoundError(
            f"Template library missing: "
            f"{TEMPLATE_PATH}"
        )

    templates = defaultdict(list)

    with np.load(
        TEMPLATE_PATH,
        allow_pickle=False
    ) as package:

        images = package["images"]
        labels = package["labels"]
        sources = package["sources"]
        fields = package["fields"]

        if not (
            len(images)
            == len(labels)
            == len(sources)
            == len(fields)
        ):

            raise ValueError(
                "Invalid template library."
            )

        for image, label, source, field in zip(
            images,
            labels,
            sources,
            fields
        ):

            templates[str(label)].append({
                "image": image,
                "source": str(source),
                "field": str(field)
            })

    missing = [
        character
        for character in "0123456789,."
        if not templates.get(character)
    ]

    if missing:

        raise ValueError(
            f"Missing templates: {missing}"
        )

    return templates


# ============================================================
# 2. NUMERICAL UTILITIES
# ============================================================

def same_price(a, b):

    if a is None or b is None:

        return False

    try:

        return abs(
            float(a) - float(b)
        ) <= PRICE_TOLERANCE + 1e-9

    except (TypeError, ValueError):

        return False


def valid_number(value):

    try:

        value = float(value)

        return bool(
            np.isfinite(value)
            and value > 0
        )

    except (TypeError, ValueError):

        return False


# ============================================================
# 3. PARTIAL OHLC VALIDATION
# ============================================================

def valid_partial_geometry(fields):

    for field in FIELDS:

        value = fields.get(field)

        if value is not None:

            if not valid_number(value):

                return False

    o = fields.get("open")
    h = fields.get("high")
    l = fields.get("low")
    c = fields.get("close")

    if h is not None:

        for value in [o, l, c]:

            if value is not None:

                if h < value:

                    return False

    if l is not None:

        for value in [o, h, c]:

            if value is not None:

                if l > value:

                    return False

    return True


def full_geometry_valid(fields):

    if any(
        fields.get(field) is None
        for field in FIELDS
    ):

        return False

    return valid_partial_geometry(fields)


def candidate_geometry_valid(
    fields,
    field,
    value
):

    candidate = dict(fields)

    candidate[field] = value

    return valid_partial_geometry(
        candidate
    )


# ============================================================
# 4. EXTRACT SHAPE-BASED CANDIDATES
# ============================================================

def get_shape_candidates(
    image,
    timeframe,
    field
):

    directory = (
        OUTPUT_DIR
        / timeframe
        / "shape"
    )

    readings = (
        phase2.extract_ohlc_candidates(
            image,
            timeframe,
            directory
        )
    )

    return readings.get(field, [])


def shape_support(value, readings):

    methods = set()

    for reading in readings:

        if same_price(
            value,
            reading.get("value")
        ):

            methods.add(
                reading.get("method")
            )

    return sorted(
        method for method in methods
        if method is not None
    )


# ============================================================
# 5. TEMPLATE CANDIDATE SELECTION
# ============================================================

def select_template_candidate(
    record,
    field,
    templates,
    working_fields,
    shape_readings
):

    report = phase4b.recognize_field(
        record,
        field,
        templates
    )

    candidates = report.get(
        "candidates", []
    )

    if not candidates:

        return {
            "accepted": False,
            "reason": "no_template_candidates",
            "report": report
        }

    eligible = []

    for candidate in candidates:

        value = candidate["value"]

        if not candidate_geometry_valid(
            working_fields,
            field,
            value
        ):

            continue

        supporting_methods = shape_support(
            value,
            shape_readings
        )

        eligible.append({
            **candidate,
            "shape_support":
                supporting_methods
        })

    if not eligible:

        return {
            "accepted": False,
            "reason": "geometry_rejected",
            "report": report
        }

    best = eligible[0]

    margin = None

    if len(eligible) > 1:

        margin = (
            best["best_similarity"]
            - eligible[1]["best_similarity"]
        )

    accepted = bool(
        best["best_similarity"]
        >= MIN_TEMPLATE_SIMILARITY

        and best["method_count"]
        >= MIN_TEMPLATE_METHODS

        and len(best["shape_support"]) >= 1

        and margin is not None

        and margin >= MIN_TEMPLATE_MARGIN
    )

    return {
        "accepted": accepted,
        "value": (
            best["value"]
            if accepted
            else None
        ),
        "best_candidate": best,
        "similarity_margin": margin,
        "reason": (
            "template_and_shape_candidate"
            if accepted
            else "insufficient_template_evidence"
        ),
        "report": report
    }


# ============================================================
# 6. OPEN PRICE RECOVERY
# ============================================================

def recover_open(
    image,
    fields,
    shape_readings
):

    timeframe = fields.get(
        "timeframe",
        "UNKNOWN"
    )

    change_readings = (
        phase4a.extract_change(
            image,
            timeframe
        )
    )

    mathematical = phase4a.summarize(
        fields,
        change_readings
    )

    valid_math = [
        candidate
        for candidate in mathematical
        if candidate["percent_valid"]
        and candidate["available_geometry_valid"]
        and candidate["method_count"] >= 3
        and candidate["channel_count"] >= 2
    ]

    direct_candidates = (
        phase2.summarize_candidates(
            shape_readings
        )
    )

    direct_candidates = [
        candidate
        for candidate in direct_candidates
        if candidate_geometry_valid(
            fields,
            "open",
            candidate["value"]
        )
    ]

    baseline = fields.get("open")

    # --------------------------------------------------------
    # A. Existing Open is uncertain.
    # Require matching direct OCR evidence and
    # mathematical reconstruction before replacement.
    # --------------------------------------------------------

    if baseline is not None:

        matching = []

        for direct in direct_candidates:

            for math in valid_math:

                if same_price(
                    direct["value"],
                    math["reconstructed_open"]
                ):

                    matching.append(
                        direct["value"]
                    )

        unique = sorted(set(matching))

        if len(unique) == 1:

            return {
                "accepted": True,
                "value": unique[0],
                "source":
                    "direct_and_mathematical",
                "direct_candidates":
                    direct_candidates,
                "mathematical_candidates":
                    mathematical
            }

        # Conflicting evidence must remain visible.

        return {
            "accepted": False,
            "value": None,
            "source":
                "conflicting_open_evidence",
            "direct_candidates":
                direct_candidates,
            "mathematical_candidates":
                mathematical
        }

    # --------------------------------------------------------
    # B. Open is missing.
    # Allow mathematical recovery as a provisional
    # candidate only if full geometry is available.
    # --------------------------------------------------------

    complete = [
        candidate
        for candidate in valid_math
        if candidate["full_geometry_available"]
    ]

    unique = sorted({
        candidate["reconstructed_open"]
        for candidate in complete
    })

    if len(unique) == 1:

        return {
            "accepted": True,
            "value": unique[0],
            "source":
                "mathematical_provisional",
            "direct_candidates":
                direct_candidates,
            "mathematical_candidates":
                mathematical
        }

    return {
        "accepted": False,
        "value": None,
        "source": "open_unresolved",
        "direct_candidates":
            direct_candidates,
        "mathematical_candidates":
            mathematical
    }


# ============================================================
# 7. AXIS PRICE RECOVERY
# ============================================================

def recover_axis_price(
    image,
    fields,
    quality
):

    close = fields.get("close")

    baseline = fields.get("axis_price")

    if close is None:

        return {
            "accepted": False,
            "value": None,
            "reason": "close_missing"
        }

    if quality.get("close") != "agreement":

        return {
            "accepted": False,
            "value": None,
            "reason": "close_uncertain"
        }

    if same_price(close, baseline):

        return {
            "accepted": True,
            "value": baseline,
            "reason": "baseline_matches_close"
        }

    directory = (
        OUTPUT_DIR
        / fields.get("timeframe", "UNKNOWN")
        / "axis"
    )

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    readings = phase2.diagnose_axis_price(
        image,
        directory
    )

    matching = [
        reading
        for reading in readings
        if same_price(
            reading.get("value"),
            close
        )
    ]

    values = sorted({
        reading["value"]
        for reading in matching
    })

    if len(values) == 1:

        return {
            "accepted": True,
            "value": values[0],
            "reason":
                "axis_candidate_matches_close",
            "matching_readings": matching,
            "all_readings": readings
        }

    return {
        "accepted": False,
        "value": None,
        "reason": "axis_unresolved",
        "all_readings": readings
    }


# ============================================================
# 8. RECORD RECOVERY DECISIONS
# ============================================================

def record_decision(
    decisions,
    fields,
    quality,
    field,
    value,
    source
):

    previous = fields.get(field)

    fields[field] = value

    quality[field] = (
        "recovered_provisional"
    )

    decisions[field] = {
        "previous_value": previous,
        "candidate_value": value,
        "source": source,
        "independently_verified": False
    }


# ============================================================
# 9. UNIFIED EXTRACTION
# ============================================================

def extract_fields(
    image_input,
    templates=None
):

    started = time.perf_counter()

    if templates is None:

        templates = load_templates()

    baseline = phase1.extract_fields(
        image_input
    )

    result = copy.deepcopy(baseline)

    fields = result.get("fields", {})

    if not fields:

        result["model_ready"] = False

        return result

    quality = result.setdefault(
        "quality", {}
    )

    image = phase1.load_image(
        image_input
    )

    timeframe = fields.get(
        "timeframe",
        "UNKNOWN"
    )

    directory = (
        OUTPUT_DIR
        / timeframe
        / "shape"
    )

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    record = {
        "image": image,
        "result": baseline
    }

    decisions = {}

    diagnostics = {}

    unresolved = []

    needs_recovery = [
        field
        for field in FIELDS
        if fields.get(field) is None
        or quality.get(field) != "agreement"
    ]

    # Run shape extraction once per screenshot,
    # not separately for every missing field.

    shape_readings = {}

    if needs_recovery:

        shape_readings = (
            phase2.extract_ohlc_candidates(
                image,
                timeframe,
                directory
            )
        )

    # --------------------------------------------------------
    # A. Recover uncertain or missing Open.
    # --------------------------------------------------------

    if "open" in needs_recovery:

        recovery = recover_open(
            image,
            fields,
            shape_readings.get("open", [])
        )

        diagnostics["open"] = recovery

        if recovery["accepted"]:

            record_decision(
                decisions,
                fields,
                quality,
                "open",
                recovery["value"],
                recovery["source"]
            )

        else:

            # Keep original value in baseline record,
            # but do not treat it as resolved.

            unresolved.append("open")

    # --------------------------------------------------------
    # B. Recover High, Low and Close.
    # --------------------------------------------------------

    for field in [
        "high",
        "low",
        "close"
    ]:

        if field not in needs_recovery:

            continue

        recovery = (
            select_template_candidate(
                record,
                field,
                templates,
                fields,
                shape_readings.get(field, [])
            )
        )

        diagnostics[field] = recovery

        if recovery["accepted"]:

            record_decision(
                decisions,
                fields,
                quality,
                field,
                recovery["value"],
                recovery["reason"]
            )

        else:

            unresolved.append(field)

    # --------------------------------------------------------
    # C. Recover axis price.
    # --------------------------------------------------------

    axis_recovery = recover_axis_price(
        image,
        fields,
        quality
    )

    diagnostics["axis_price"] = (
        axis_recovery
    )

    if axis_recovery["accepted"]:

        if not same_price(
            fields.get("axis_price"),
            axis_recovery["value"]
        ):

            record_decision(
                decisions,
                fields,
                quality,
                "axis_price",
                axis_recovery["value"],
                axis_recovery["reason"]
            )

    else:

        unresolved.append("axis_price")

    # --------------------------------------------------------
    # D. Final consistency checks.
    # --------------------------------------------------------

    for field in FIELDS:

        if fields.get(field) is None:

            unresolved.append(field)

    unresolved = sorted(set(unresolved))

    geometry_valid = full_geometry_valid(
        fields
    )

    axis_consistent = same_price(
        fields.get("axis_price"),
        fields.get("close")
    )

    # Preserve baseline warnings for audit,
    # but separate them from current validation.

    result["original_issues"] = (
        copy.deepcopy(
            baseline.get("issues", [])
        )
    )

    issues = []

    if unresolved:

        issues.append(
            "Unresolved fields: "
            + ", ".join(unresolved)
        )

    if not geometry_valid:

        issues.append(
            "Incomplete or invalid OHLC geometry."
        )

    if not axis_consistent:

        issues.append(
            "Close and axis price are inconsistent."
        )

    if decisions:

        issues.append(
            "Recovered candidates require "
            "independent verification."
        )

    if fields.get("crosshair_status") not in (
        None,
        "not_detected",
        "clear"
    ):

        issues.append(
            "Possible crosshair interference."
        )

    issues.append(
        "Completed candle identity "
        "not independently verified."
    )

    result["module_version"] = (
        MODULE_VERSION
    )

    result["fields"] = fields

    result["quality"] = quality

    result["ohlc"] = {
        field: fields[field]
        for field in FIELDS
        if fields.get(field) is not None
    }

    result["ohlc_geometry_valid"] = (
        geometry_valid
    )

    result["uncertain"] = [
        field
        for field in FIELDS
        if quality.get(field) != "agreement"
        or field in unresolved
    ]

    result["issues"] = issues

    result["phase4c"] = {
        "baseline_fields":
            baseline.get("fields", {}),
        "recovery_decisions":
            decisions,
        "diagnostics":
            diagnostics,
        "unresolved_fields":
            unresolved,
        "geometry_valid":
            geometry_valid,
        "axis_consistent":
            axis_consistent,
        "independent_verification":
            False,
        "processing_seconds":
            round(
                time.perf_counter() - started,
                2
            )
    }

    # Never treat reference recovery as
    # completed-candle verification.

    result["model_ready"] = False

    result["status"] = "review_required"

    return result


# ============================================================
# 10. BATCH VALIDATION
# ============================================================

def verify_batch(images):

    templates = load_templates()

    results = []

    for image in images:

        print(
            "\nProcessing:",
            image,
            flush=True
        )

        results.append(
            extract_fields(
                image,
                templates
            )
        )

    timeframes = [
        result.get(
            "fields", {}
        ).get("timeframe")
        for result in results
    ]

    batch_valid = bool(
        len(results) == 3
        and set(timeframes)
        == REQUIRED_TIMEFRAMES
    )

    unresolved = []

    for result in results:

        timeframe = result.get(
            "fields", {}
        ).get("timeframe")

        for field in result.get(
            "phase4c", {}
        ).get("unresolved_fields", []):

            unresolved.append({
                "timeframe": timeframe,
                "field": field
            })

    return {
        "module_version": MODULE_VERSION,
        "results": results,
        "timeframes_complete": batch_valid,
        "unresolved_fields": unresolved,
        "historical_verification_complete":
            False,
        "model_ready": False,
        "status": "review_required"
    }


# ============================================================
# 11. PRINT UNIFIED REPORT
# ============================================================

def print_report(report):

    print("\n" + "=" * 75)

    print("BTCUSD OCR — PHASE 4C")

    print("=" * 75)

    for result in report["results"]:

        fields = result.get("fields", {})

        phase = result.get("phase4c", {})

        baseline = phase.get(
            "baseline_fields", {}
        )

        decisions = phase.get(
            "recovery_decisions", {}
        )

        unresolved = phase.get(
            "unresolved_fields", []
        )

        print("\n" + "=" * 75)

        print(
            "TIMEFRAME:",
            fields.get("timeframe")
        )

        print("=" * 75)

        for field in [
            "open",
            "high",
            "low",
            "close",
            "axis_price"
        ]:

            if field in unresolved:

                status = "UNRESOLVED"

            elif field in decisions:

                status = (
                    "RECOVERED_PROVISIONAL"
                )

            else:

                status = "BASELINE"

            print(
                f"{field.upper():12} "
                f"OLD={str(baseline.get(field)):12} "
                f"NEW={str(fields.get(field)):12} "
                f"{status}"
            )

            if field in decisions:

                print(
                    "  Source:",
                    decisions[field]["source"]
                )

        print(
            "\nOHLC geometry valid:",
            phase.get("geometry_valid")
        )

        print(
            "Axis consistent:",
            phase.get("axis_consistent")
        )

        print(
            "Unresolved:",
            unresolved
        )

        print(
            "Processing seconds:",
            phase.get("processing_seconds")
        )

    print("\n" + "=" * 75)

    print(
        "Timeframe batch valid:",
        report["timeframes_complete"]
    )

    print(
        "Unresolved fields:",
        report["unresolved_fields"]
    )

    print("Original OCR modified: NO")
    print("Previous phases modified: NO")
    print("ML/DL modified: NO")
    print("Independent verification: NO")
    print("Model ready: NO")

    print("=" * 75)


# ============================================================
# 12. COMMAND LINE EXECUTION
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "images",
        nargs="*"
    )

    parser.add_argument(
        "--output",
        default="ocr_phase4c_report.json"
    )

    args = parser.parse_args()

    screenshot_dir = (
        Path.home()
        / "OneDrive"
        / "Pictures"
        / "Screenshots"
    )

    images = args.images or [
        screenshot_dir /
        "Screenshot 2026-12-03 123944.png",

        screenshot_dir /
        "Screenshot 2026-12-03 123924.png",

        screenshot_dir /
        "Screenshot 2026-12-03 123854.png"
    ]

    missing = [
        str(path)
        for path in images
        if not Path(path).exists()
    ]

    if missing:

        raise FileNotFoundError(
            "Missing screenshots:\n"
            + "\n".join(missing)
        )

    started = time.perf_counter()

    report = verify_batch(images)

    print_report(report)

    Path(args.output).write_text(
        json.dumps(
            report,
            indent=2,
            default=str
        ),
        encoding="utf-8"
    )

    print(
        "\nReport saved:",
        args.output
    )

    print(
        "Total processing seconds:",
        round(
            time.perf_counter() - started,
            2
        )
    )
