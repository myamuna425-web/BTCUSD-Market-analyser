
# ============================================================
# BTCUSD HYBRID OCR — PHASE 4A
# Candle change extraction and mathematical recovery
# ============================================================

import argparse
import json
import re
from pathlib import Path
from decimal import Decimal
from collections import Counter

import cv2
import numpy as np
import pytesseract

import hybrid_ocr_phase1 as phase1


MODULE_VERSION = "3.1.4-PHASE4A"

CHANGE_REGION = (482, 54, 600, 75)

OUTPUT_DIR = Path("OCR_Phase4A_Diagnostics")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. PARSE CANDLE CHANGE
# ============================================================

def parse_change(text):

    text = str(text).strip()

    text = text.replace("−", "-")
    text = text.replace("–", "-")
    text = text.replace(" ", "")

    pattern = (
        r"^([+-]?"
        r"(?:\d{1,3}(?:,\d{3})+|\d+)"
        r"\.\d{1,2})"
        r"\(([+-]?\d+\.\d{1,2})%\)$"
    )

    match = re.fullmatch(pattern, text)

    if not match:
        return None

    try:

        change = Decimal(
            match.group(1).replace(",", "")
        )

        percent = Decimal(match.group(2))

        if not change.is_finite():
            return None

        if not percent.is_finite():
            return None

        return {
            "change": float(change),
            "percent": float(percent)
        }

    except Exception:

        return None


# ============================================================
# 2. PREPROCESSING
# ============================================================

def prepare(source, scale, method):

    enlarged = cv2.resize(
        source,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC
    )

    enlarged = cv2.normalize(
        enlarged,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    if method == "otsu":

        _, enlarged = cv2.threshold(
            enlarged,
            0,
            255,
            cv2.THRESH_BINARY
            + cv2.THRESH_OTSU
        )

    elif method == "adaptive":

        enlarged = cv2.adaptiveThreshold(
            enlarged,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            -3
        )

    if np.median(enlarged) < 128:

        enlarged = 255 - enlarged

    return cv2.copyMakeBorder(
        enlarged,
        20, 20, 20, 20,
        cv2.BORDER_CONSTANT,
        value=255
    )


# ============================================================
# 3. EXTRACT CANDLE CHANGE
# ============================================================

def extract_change(image, timeframe):

    rgb = phase1.crop_region(
        image,
        CHANGE_REGION
    )

    gray = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2GRAY
    )

    bright = np.max(
        rgb,
        axis=2
    ).astype(np.uint8)

    r, g, b = cv2.split(
        rgb.astype(np.int16)
    )

    red = np.minimum(
        r - g,
        r - b
    )

    green = np.minimum(
        g - r,
        g - b
    )

    contrast = np.clip(
        np.maximum(red, green),
        0,
        255
    ).astype(np.uint8)

    channels = {
        "gray": gray,
        "bright": bright,
        "contrast": contrast
    }

    readings = []

    configurations = [
        ("gray", 4, "otsu"),
        ("gray", 6, "otsu"),
        ("bright", 4, "otsu"),
        ("bright", 6, "otsu"),
        ("contrast", 4, "otsu"),
        ("contrast", 6, "otsu"),
        ("gray", 6, "adaptive"),
        ("contrast", 6, "adaptive")
    ]

    for channel, scale, method in configurations:

        prepared = prepare(
            channels[channel],
            scale,
            method
        )

        name = (
            f"{timeframe}_{channel}"
            f"_{scale}_{method}"
        )

        cv2.imwrite(
            str(OUTPUT_DIR / f"{name}.png"),
            prepared
        )

        error = None

        try:

            text = pytesseract.image_to_string(
                prepared,
                config=(
                    "--oem 3 --psm 7 "
                    "-c tessedit_char_whitelist="
                    "0123456789.,+-()%−"
                ),
                timeout=5
            ).strip()

        except Exception as exc:

            text = ""
            error = str(exc)

        readings.append({
            "method": name,
            "channel": channel,
            "raw_text": text,
            "parsed": parse_change(text),
            "error": error
        })

    return readings


# ============================================================
# 4. RECONSTRUCT OPEN
# ============================================================

def reconstruct_open(close, change):

    if close is None or change is None:

        return None

    close = Decimal(str(close))
    change = Decimal(str(change))

    recovered = close - change

    if not recovered.is_finite():

        return None

    if recovered <= 0:

        return None

    return float(recovered)


# ============================================================
# 5. VALIDATE PERCENTAGE AND OHLC
# ============================================================

def validate_candidate(fields, parsed):

    close = fields.get("close")

    if close is None:

        return None

    change = parsed["change"]
    percent = parsed["percent"]

    recovered = reconstruct_open(
        close,
        change
    )

    if recovered is None:

        return None

    calculated_percent = (
        change / recovered
    ) * 100

    percent_error = abs(
        calculated_percent - percent
    )

    # Displayed percentage is rounded
    # to two decimal places.

    percent_valid = (
        percent_error <= 0.005001
    )

    high = fields.get("high")
    low = fields.get("low")

    geometry_valid = True

    if high is not None:

        geometry_valid &= (
            high >= max(recovered, close)
        )

    if low is not None:

        geometry_valid &= (
            low <= min(recovered, close)
        )

    if high is not None and low is not None:

        geometry_valid &= high >= low

    baseline_open = fields.get("open")

    return {
        "reconstructed_open": recovered,
        "change": change,
        "displayed_percent": percent,
        "calculated_percent": calculated_percent,
        "percent_error": percent_error,
        "percent_valid": bool(percent_valid),
        "available_geometry_valid":
            bool(geometry_valid),
        "full_geometry_available":
            high is not None and low is not None,
        "baseline_open": baseline_open,
        "baseline_difference": (
            abs(recovered - baseline_open)
            if baseline_open is not None
            else None
        ),
        "source": "close_minus_candle_change",
        "independently_verified": False
    }


# ============================================================
# 6. SUMMARIZE RECOVERY CANDIDATES
# ============================================================

def summarize(fields, readings):

    candidates = {}

    for reading in readings:

        parsed = reading["parsed"]

        if parsed is None:

            continue

        candidate = validate_candidate(
            fields,
            parsed
        )

        if candidate is None:

            continue

        key = (
            candidate["reconstructed_open"],
            candidate["change"],
            candidate["displayed_percent"]
        )

        if key not in candidates:

            candidates[key] = {
                **candidate,
                "methods": [],
                "channels": []
            }

        candidates[key]["methods"].append(
            reading["method"]
        )

        candidates[key]["channels"].append(
            reading["channel"]
        )

    results = []

    for candidate in candidates.values():

        candidate["method_count"] = len(
            set(candidate["methods"])
        )

        candidate["channel_count"] = len(
            set(candidate["channels"])
        )

        results.append(candidate)

    return results


# ============================================================
# 7. PHASE 4A INTEGRATION
# ============================================================

def extract_fields(image_input):

    result = phase1.extract_fields(
        image_input
    )

    fields = result.get("fields", {})

    if not fields:

        return result

    timeframe = (
        fields.get("timeframe")
        or "UNKNOWN"
    )

    image = phase1.load_image(
        image_input
    )

    readings = extract_change(
        image,
        timeframe
    )

    candidates = summarize(
        fields,
        readings
    )

    result["module_version"] = MODULE_VERSION

    result["phase4a_diagnostics"] = {
        "change_readings": readings,
        "reconstruction_candidates": candidates,
        "original_fields_modified": False,
        "candidate_promotion": False
    }

    result["model_ready"] = False
    result["status"] = "review_required"

    return result


# ============================================================
# 8. PRINT RESULTS
# ============================================================

def print_result(result):

    fields = result.get("fields", {})

    diagnostics = result.get(
        "phase4a_diagnostics",
        {}
    )

    print("\n" + "=" * 70)

    print("TIMEFRAME:", fields.get("timeframe"))
    print("BASELINE OPEN:", fields.get("open"))
    print("BASELINE CLOSE:", fields.get("close"))

    print("=" * 70)

    print("\nCANDLE CHANGE OCR")

    for reading in diagnostics.get(
        "change_readings", []
    ):

        print(
            f"{reading['method']:30} "
            f"RAW={reading['raw_text']!r} "
            f"PARSED={reading['parsed']}"
        )

    print("\nRECONSTRUCTION CANDIDATES")

    candidates = diagnostics.get(
        "reconstruction_candidates",
        []
    )

    if not candidates:

        print("NO VALID RECONSTRUCTION CANDIDATES")

    for candidate in candidates:

        print(
            json.dumps(
                candidate,
                indent=2
            )
        )


# ============================================================
# 9. EXECUTION
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "images",
        nargs="*"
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

    results = []

    for image in images:

        print("\nProcessing:", image, flush=True)

        result = extract_fields(image)

        results.append(result)

        print_result(result)

    report_path = Path(
        "ocr_phase4a_report.json"
    )

    report_path.write_text(
        json.dumps(
            results,
            indent=2,
            default=str
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)

    print("Original OCR modified: NO")
    print("Phase 1 modified: NO")
    print("ML/DL modified: NO")
    print("Candidate promotion: DISABLED")
    print("Model ready: NO")

    print("Report saved:", report_path)

    print("=" * 70)
