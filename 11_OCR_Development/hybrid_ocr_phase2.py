
# ============================================================
# BTCUSD HYBRID OCR — V3.1.2 PHASE 2
# ============================================================
# Experimental candlestick interference removal
# Individual OHLC extraction
# Original OCR and Phase 1 preserved
# No ML/DL modifications
# ============================================================

import argparse
import json
import re
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import pytesseract

import hybrid_ocr_phase1 as phase1


MODULE_VERSION = "3.1.2-PHASE2"

OUTPUT_DIR = Path("OCR_Phase2_Diagnostics")

FIELD_REGIONS = {
    "open":  (225, 54, 282, 75),
    "high":  (294, 54, 350, 75),
    "low":   (359, 54, 416, 75),
    "close": (425, 54, 483, 75),
}

HEADER_REGION = (205, 40, 490, 95)

SCALE = 6

OCR_TIMEOUT = 10


# ============================================================
# 1. STRICT NUMERICAL PARSING
# ============================================================

def parse_number(text):

    text = str(text).strip()

    pattern = (
        r"(?:"
        r"\d{1,3}(?:,\d{3})+"
        r"|"
        r"\d{4,7}"
        r")"
        r"\.\d{1,2}"
    )

    if not re.fullmatch(pattern, text):

        return None

    try:

        value = float(text.replace(",", ""))

        if np.isfinite(value) and value > 0:

            return value

    except ValueError:

        pass

    return None


# ============================================================
# 2. COLOR CONTRAST EXTRACTION
# ============================================================

def color_contrast(rgb):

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

    contrast = np.maximum(red, green)

    return np.clip(
        contrast,
        0,
        255
    ).astype(np.uint8)


# ============================================================
# 3. CANDLESTICK SHAPE DETECTION
# ============================================================

def detect_candle_shapes(rgb):

    contrast = color_contrast(rgb)

    _, foreground = cv2.threshold(
        contrast,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    h, w = foreground.shape

    # Long vertical structures are candidate wicks.
    # The kernel is longer than normal header text.

    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (1, max(12, round(h * 0.40)))
    )

    wick_mask = cv2.morphologyEx(
        foreground,
        cv2.MORPH_OPEN,
        vertical_kernel
    )

    # Wide solid vertical structures are
    # candidate candle bodies.

    body_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (
            max(3, round(w * 0.012)),
            max(10, round(h * 0.35))
        )
    )

    body_mask = cv2.morphologyEx(
        foreground,
        cv2.MORPH_OPEN,
        body_kernel
    )

    combined_mask = cv2.bitwise_or(
        wick_mask,
        body_mask
    )

    return {
        "foreground": foreground,
        "wick_mask": wick_mask,
        "body_mask": body_mask,
        "combined_mask": combined_mask,
    }


# ============================================================
# 4. REMOVE IDENTIFIABLE CANDLE PIXELS
# ============================================================

def remove_candle_shapes(rgb):

    masks = detect_candle_shapes(rgb)

    gray = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2GRAY
    )

    contrast = color_contrast(rgb)

    wick_removed = contrast.copy()

    wick_removed[
        masks["wick_mask"] > 0
    ] = 0

    body_removed = contrast.copy()

    body_removed[
        masks["body_mask"] > 0
    ] = 0

    combined_removed = contrast.copy()

    combined_removed[
        masks["combined_mask"] > 0
    ] = 0

    return {
        "gray": gray,
        "contrast": contrast,
        "wick_removed": wick_removed,
        "body_removed": body_removed,
        "combined_removed": combined_removed,
        "masks": masks,
    }


# ============================================================
# 5. OCR IMAGE PREPROCESSING
# ============================================================

def prepare_image(source, method="otsu"):

    source = cv2.resize(
        source,
        None,
        fx=SCALE,
        fy=SCALE,
        interpolation=cv2.INTER_CUBIC
    )

    source = cv2.normalize(
        source,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    if method == "otsu":

        _, prepared = cv2.threshold(
            source,
            0,
            255,
            cv2.THRESH_BINARY
            + cv2.THRESH_OTSU
        )

    elif method == "adaptive":

        prepared = cv2.adaptiveThreshold(
            source,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            -3
        )

    else:

        prepared = source

    if np.median(prepared) < 128:

        prepared = 255 - prepared

    return cv2.copyMakeBorder(
        prepared,
        20, 20, 20, 20,
        cv2.BORDER_CONSTANT,
        value=255
    )


# ============================================================
# 6. OCR NUMERICAL RECOGNITION
# ============================================================

def read_number(image, psm=7):

    try:

        text = pytesseract.image_to_string(
            image,
            config=(
                f"--oem 3 --psm {psm} "
                "-c tessedit_char_whitelist="
                "0123456789.,"
            ),
            timeout=OCR_TIMEOUT
        ).strip()

        return text, None

    except Exception as exc:

        return "", str(exc)


# ============================================================
# 7. EXTRACT INDIVIDUAL HEADER FIELDS
# ============================================================

def crop_from_header(
    source,
    field_region,
    image_size
):

    image_w, image_h = image_size

    hx1, hy1, _, _ = HEADER_REGION

    x1, y1, x2, y2 = field_region

    sx = image_w / phase1.REFERENCE_WIDTH
    sy = image_h / phase1.REFERENCE_HEIGHT

    left = round(x1 * sx) - round(hx1 * sx)
    top = round(y1 * sy) - round(hy1 * sy)

    right = round(x2 * sx) - round(hx1 * sx)
    bottom = round(y2 * sy) - round(hy1 * sy)

    return source[
        max(0, top):bottom,
        max(0, left):right
    ]


def extract_ohlc_candidates(
    image,
    timeframe,
    output_dir
):

    header = phase1.crop_region(
        image,
        HEADER_REGION
    )

    processed = remove_candle_shapes(
        header
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    cv2.imwrite(
        str(output_dir / "original_header.png"),
        cv2.cvtColor(
            header,
            cv2.COLOR_RGB2BGR
        )
    )

    for name, mask in processed["masks"].items():

        cv2.imwrite(
            str(output_dir / f"{name}.png"),
            mask
        )

    methods = [
        ("gray", "otsu"),
        ("gray", "adaptive"),
        ("contrast", "otsu"),
        ("wick_removed", "otsu"),
        ("body_removed", "otsu"),
        ("combined_removed", "otsu"),
        ("combined_removed", "adaptive"),
    ]

    results = {}

    for field, region in FIELD_REGIONS.items():

        readings = []

        for source_name, threshold in methods:

            source = processed[source_name]

            cropped = crop_from_header(
                source,
                region,
                image.size
            )

            if cropped.size == 0:

                continue

            prepared = prepare_image(
                cropped,
                threshold
            )

            method_name = (
                f"{source_name}_{threshold}"
            )

            cv2.imwrite(
                str(
                    output_dir /
                    f"{field}_{method_name}.png"
                ),
                prepared
            )

            text, error = read_number(
                prepared
            )

            value = parse_number(text)

            readings.append({
                "method": method_name,
                "family": source_name,
                "raw_text": text,
                "value": value,
                "error": error,
            })

        results[field] = readings

    return results


# ============================================================
# 8. ANALYZE CANDIDATE AGREEMENT
# ============================================================

def summarize_candidates(readings):

    support = defaultdict(set)

    for reading in readings:

        value = reading.get("value")

        if value is not None:

            support[value].add(
                reading["family"]
            )

    candidates = [
        {
            "value": value,
            "method_families": sorted(families),
            "support_count": len(families),
        }
        for value, families in support.items()
    ]

    candidates.sort(
        key=lambda row: (
            -row["support_count"],
            row["value"]
        )
    )

    return candidates


# ============================================================
# 9. OHLC GEOMETRY CHECK
# ============================================================

def validate_ohlc(fields):

    values = [
        fields.get("open"),
        fields.get("high"),
        fields.get("low"),
        fields.get("close"),
    ]

    if any(value is None for value in values):

        return False

    try:

        o, h, l, c = map(float, values)

        return bool(
            all(np.isfinite([o, h, l, c]))
            and min(o, h, l, c) > 0
            and l <= min(o, c)
            and h >= max(o, c)
            and h >= l
        )

    except (ValueError, TypeError):

        return False


# ============================================================
# 10. ADDITIONAL AXIS PRICE DIAGNOSTICS
# ============================================================

def diagnose_axis_price(image, output_dir):

    axis = phase1.crop_region(
        image,
        phase1.PRICE_AXIS_REGION
    )

    r, g, b = cv2.split(
        axis.astype(np.int16)
    )

    colored = (
        ((r - g > 35) & (r - b > 20))
        |
        ((g - r > 25) & (g - b > 10))
    ).astype(np.uint8) * 255

    colored = cv2.morphologyEx(
        colored,
        cv2.MORPH_CLOSE,
        np.ones((3, 5), np.uint8)
    )

    _, _, stats, _ = (
        cv2.connectedComponentsWithStats(
            colored
        )
    )

    readings = []

    for label_id, (x, y, w, h, area) in enumerate(
        stats[1:]
    ):

        if w < axis.shape[1] * 0.50:

            continue

        if not 18 <= h <= 50:

            continue

        label = axis[
            max(0, y - 1):
            min(axis.shape[0], y + h + 1),
            :
        ]

        white = np.min(
            label,
            axis=2
        )

        middle = label.shape[0] // 2

        for threshold in [145, 155, 160, 170, 180, 185]:

            mask = (
                white >= threshold
            ).astype(np.uint8) * 255

            price_mask = mask[:middle+1, :]

            prepared = phase1.prepare_text(
                price_mask
            )

            for psm in [7, 8]:

                text, error = read_number(
                    prepared,
                    psm=psm
                )

                value = parse_number(text)

                readings.append({
                    "label_id": label_id,
                    "threshold": threshold,
                    "psm": psm,
                    "raw_text": text,
                    "value": value,
                    "error": error,
                })

            cv2.imwrite(
                str(
                    output_dir /
                    f"axis_{label_id}_{threshold}.png"
                ),
                prepared
            )

    return readings


# ============================================================
# 11. PHASE 2 INTEGRATION
# ============================================================

def extract_fields(image_input):

    result = phase1.extract_fields(
        image_input
    )

    fields = result.get("fields", {})

    if not fields:

        return result

    image = phase1.load_image(
        image_input
    )

    timeframe = (
        fields.get("timeframe")
        or "UNKNOWN"
    )

    output_dir = OUTPUT_DIR / timeframe

    readings = extract_ohlc_candidates(
        image,
        timeframe,
        output_dir
    )

    candidate_summary = {
        field: summarize_candidates(values)
        for field, values in readings.items()
    }

    axis_readings = diagnose_axis_price(
        image,
        output_dir
    )

    result["module_version"] = MODULE_VERSION

    result["phase2_diagnostics"] = {
        "timeframe": timeframe,
        "ohlc_readings": readings,
        "ohlc_candidates": candidate_summary,
        "axis_readings": axis_readings,
        "baseline_ohlc_geometry_valid":
            validate_ohlc(fields),
        "original_values_modified": False,
        "candidate_selection_verified": False,
        "diagnostic_directory": str(output_dir),
    }

    # IMPORTANT:
    # Phase 2 is diagnostic only.
    # Do not automatically promote OCR candidates.

    result["model_ready"] = False

    result["status"] = "review_required"

    return result


# ============================================================
# 12. BATCH TEST
# ============================================================

def verify_batch(images):

    results = [
        extract_fields(image)
        for image in images
    ]

    timeframes = [
        result.get("fields", {}).get(
            "timeframe"
        )
        for result in results
    ]

    return {
        "module_version": MODULE_VERSION,
        "results": results,
        "timeframes_complete": (
            len(results) == 3
            and set(timeframes)
            == {"15M", "1H", "4H"}
        ),
        "model_ready": False,
        "status": "review_required",
    }


# ============================================================
# 13. PRINT DIAGNOSTIC RESULTS
# ============================================================

def print_report(report):

    print("=" * 75)
    print("BTCUSD OCR — PHASE 2 DIAGNOSTICS")
    print("=" * 75)

    for result in report["results"]:

        fields = result.get("fields", {})

        diagnostics = result.get(
            "phase2_diagnostics", {}
        )

        print("\n" + "=" * 75)

        print(
            "TIMEFRAME:",
            fields.get("timeframe")
        )

        print("=" * 75)

        for field, readings in diagnostics.get(
            "ohlc_readings", {}
        ).items():

            print(
                f"\n{field.upper()} | "
                f"Baseline: {fields.get(field)}"
            )

            print("-" * 65)

            for reading in readings:

                print(
                    f"{reading['method']:30} "
                    f"RAW={reading['raw_text']!r:18} "
                    f"VALUE={reading['value']}"
                )

            print("Candidate summary:")

            for candidate in diagnostics[
                "ohlc_candidates"
            ][field]:

                print(
                    f"  {candidate['value']} | "
                    f"Support: "
                    f"{candidate['support_count']} | "
                    f"{candidate['method_families']}"
                )

        print("\nAXIS PRICE DIAGNOSTICS")

        print(
            "Baseline:",
            fields.get("axis_price")
        )

        for reading in diagnostics.get(
            "axis_readings", []
        ):

            print(
                f"Threshold={reading['threshold']} "
                f"PSM={reading['psm']} "
                f"RAW={reading['raw_text']!r} "
                f"VALUE={reading['value']}"
            )

    print("\n" + "=" * 75)

    print("Original OCR modified: NO")
    print("Phase 1 modified: NO")
    print("ML/DL modified: NO")
    print("Candidate promotion: DISABLED")
    print("Model ready: NO")

    print("=" * 75)


# ============================================================
# 14. COMMAND LINE EXECUTION
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "images",
        nargs="*"
    )

    parser.add_argument(
        "--output",
        default="ocr_phase2_report.json"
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
        "Screenshot 2026-12-03 123854.png",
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

    print("\nReport saved:", args.output)

    print(
        "Diagnostic images saved:",
        OUTPUT_DIR.resolve()
    )
