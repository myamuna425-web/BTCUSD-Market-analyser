# ============================================================
# STAGE 2B — OHLC AND AXIS PREPROCESSING
# ============================================================

import json
import re
import time
import ast
from pathlib import Path
from collections import Counter
from decimal import Decimal

import cv2
import numpy as np
import pytesseract

import hybrid_ocr_final as ocr

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path.cwd()

SCREENSHOT_DIR = Path(
    r"C:\Users\Yamuna M\OneDrive\Pictures\Screenshots"
)

REFERENCE_PATH = ROOT / "ocr_final_validation_report.json"

STAGE2_PATH = (
    ROOT / "OCR_Stage2_Preprocessing" / "Stage2_Report.json"
)

OUTPUT_DIR = ROOT / "OCR_Stage2B_Preprocessing"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "Stage2B_Report.json"

# Reference chart dimensions
REF_WIDTH = 1535
REF_HEIGHT = 862

# Approximate OHLC locations.
# Multiple crop boundaries will be tested.
HEADER_REGIONS = {
    "open": (215, 54, 282, 74),
    "high": (282, 54, 350, 74),
    "low": (350, 54, 416, 74),
    "close": (416, 54, 483, 74)
}

# ============================================================
# 2. LOAD PREVIOUS RESULTS
# ============================================================

with open(REFERENCE_PATH, encoding="utf-8") as f:
    references = json.load(f)

with open(STAGE2_PATH, encoding="utf-8") as f:
    stage2 = json.load(f)

# Only investigate unresolved development cases.
# These filenames select test cases, not OCR answers.

TEST_CASES = {
    "2026-12-05 220434": ["axis_price"],
    "2026-12-05 220511": ["countdown"],
    "2026-12-05 220531": ["open", "close"],
    "2026-12-03 123854": ["open"],
    "2026-12-03 123944": ["open", "high"]
}

# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def find_image(filename):

    stem = re.sub(
        r"\(\d+\)$", "", Path(filename).stem
    )

    for folder in [ROOT, SCREENSHOT_DIR]:

        direct = folder / filename

        if direct.exists():
            return direct

        for ext in [".png", ".webp", ".jpg", ".jpeg"]:

            candidate = folder / (stem + ext)

            if candidate.exists():
                return candidate

    raise FileNotFoundError(filename)


def save_image(path, image):

    if image.size == 0:
        return

    if image.ndim == 3:
        image = cv2.cvtColor(
            image, cv2.COLOR_RGB2BGR
        )

    cv2.imwrite(str(path), image)


def crop_scaled(image, box):

    height, width = image.shape[:2]

    x1, y1, x2, y2 = box

    x1 = max(0, round(x1 * width / REF_WIDTH))
    x2 = min(width, round(x2 * width / REF_WIDTH))

    y1 = max(0, round(y1 * height / REF_HEIGHT))
    y2 = min(height, round(y2 * height / REF_HEIGHT))

    return image[y1:y2, x1:x2].copy()


def parse_price(text):

    text = text.strip().replace(" ", "")

    if not re.fullmatch(
        r"(?:\d{1,3}(?:,\d{3})+|\d{4,7})"
        r"\.\d{1,2}",
        text
    ):
        return None

    try:
        value = Decimal(text.replace(",", ""))

        return float(value) if value > 0 else None

    except Exception:
        return None


def parse_timer(text, timeframe):

    text = text.strip().replace(" ", "")

    limits = {
        "15M": 900,
        "1H": 3600,
        "4H": 14400
    }

    if timeframe not in limits:
        return None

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

    if not 0 <= seconds <= limits[timeframe]:
        return None

    return seconds


def timer_candidates(text, timeframe):

    values = []

    direct = parse_timer(text, timeframe)

    if direct is not None:
        values.append({
            "value": direct,
            "source": "direct"
        })

    # Recover a missing colon only as a candidate.
    # Never automatically accept reconstructed values.

    digits = text.strip().replace(" ", "")

    if digits.isdigit():

        formatted = []

        if len(digits) in [3, 4]:
            formatted.append(
                digits[:-2] + ":" + digits[-2:]
            )

        if len(digits) in [5, 6]:
            formatted.append(
                digits[:-4] + ":"
                + digits[-4:-2] + ":"
                + digits[-2:]
            )

        for candidate in formatted:

            value = parse_timer(
                candidate, timeframe
            )

            if value is not None:

                values.append({
                    "value": value,
                    "source": "colon_reconstruction"
                })

    return values


# ============================================================
# 4. POSITION-ASSISTED OHLC CROPPING
# ============================================================

def header_crops(image, field):

    x1, y1, x2, y2 = HEADER_REGIONS[field]

    offsets = [
        (0, 0, 0, 0),
        (-3, -4, 3, 0),
        (4, -4, 0, 0),
        (8, -4, -2, 0),
        (4, 0, -3, 0),
        (4, -6, 2, -2)
    ]

    crops = {}

    for index, (a, b, c, d) in enumerate(offsets):

        box = (
            x1 + a,
            y1 + b,
            x2 + c,
            y2 + d
        )

        crop = crop_scaled(image, box)

        if crop.size:

            crops[f"crop_{index}"] = crop

    return crops


# ============================================================
# 5. STROKE-PRESERVING CANDLE SUPPRESSION
# ============================================================

def remove_long_vertical_lines(mask):

    height, width = mask.shape

    # Detect strokes substantially taller than
    # normal characters inside the text crop.

    kernel_height = max(
        3, round(height * 0.85)
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (1, kernel_height)
    )

    vertical = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    cleaned = cv2.subtract(
        mask, vertical
    )

    return cleaned


def remove_large_components(mask):

    height, width = mask.shape

    count, labels, stats, _ = (
        cv2.connectedComponentsWithStats(mask)
    )

    cleaned = mask.copy()

    for i in range(1, count):

        x, y, w, h, area = stats[i]

        # Conservative removal of large components
        # touching the upper and lower boundaries.

        touches_top = y <= 1
        touches_bottom = y + h >= height - 1

        wide_component = (
            w >= max(5, width * 0.12)
        )

        if (
            touches_top
            and touches_bottom
            and wide_component
        ):
            cleaned[labels == i] = 0

    return cleaned


# ============================================================
# 6. OHLC PREPROCESSING VARIANTS
# ============================================================

def normalize_text(channel):

    enlarged = cv2.resize(
        channel,
        None,
        fx=6,
        fy=6,
        interpolation=cv2.INTER_CUBIC
    )

    normalized = cv2.normalize(
        enlarged,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    if np.median(normalized) < 128:
        normalized = 255 - normalized

    return normalized


def header_variants(crop):

    rgb = crop.astype(np.int16)

    r, g, b = cv2.split(rgb)

    gray = cv2.cvtColor(
        crop, cv2.COLOR_RGB2GRAY
    )

    maximum = np.max(
        crop, axis=2
    ).astype(np.uint8)

    red_strength = np.clip(
        r - np.maximum(g, b),
        0, 255
    ).astype(np.uint8)

    green_strength = np.clip(
        g - np.maximum(r, b),
        0, 255
    ).astype(np.uint8)

    # Select the dominant colour family without
    # using any reference price.

    dominant = (
        red_strength
        if red_strength.sum() >= green_strength.sum()
        else green_strength
    )

    variants = {
        "gray": normalize_text(gray),
        "maximum": normalize_text(maximum),
        "colour": normalize_text(dominant)
    }

    _, foreground = cv2.threshold(
        dominant,
        0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    wick_removed = remove_long_vertical_lines(
        foreground
    )

    body_removed = remove_large_components(
        foreground
    )

    combined = remove_large_components(
        wick_removed
    )

    variants["wick_removed"] = normalize_text(
        wick_removed
    )

    variants["body_removed"] = normalize_text(
        body_removed
    )

    variants["combined_removed"] = normalize_text(
        combined
    )

    return variants


# ============================================================
# 7. AXIS LABEL DETECTION
# ============================================================

def axis_crops(image):

    height, width = image.shape[:2]

    x0 = int(width * 0.95)
    y0 = int(height * 0.05)

    axis = image[
        y0:int(height * 0.89),
        x0:
    ]

    r, g, b = cv2.split(
        axis.astype(np.int16)
    )

    mask = (
        (
            ((r - g > 30) & (r - b > 20))
            |
            ((g - r > 20) & (g - b > 8))
        ).astype(np.uint8) * 255
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        np.ones((3, 5), np.uint8)
    )

    _, _, stats, _ = (
        cv2.connectedComponentsWithStats(mask)
    )

    crops = {}

    for i, (x, y, w, h, area) in enumerate(stats[1:]):

        if w < axis.shape[1] * 0.30:
            continue

        if h < 5 or h > height * 0.07:
            continue

        # Include horizontal margins to avoid
        # losing leading and trailing digits.

        crop = axis[
            max(0, y - 1):min(axis.shape[0], y+h+1),
            max(0, x - 4):min(axis.shape[1], x+w+4)
        ]

        if crop.size:

            crops[f"label_{i}"] = crop.copy()

    return crops


def axis_line_crops(crop, field):

    height, width = crop.shape[:2]

    if height < 15:
        return {"single_line": crop}

    regions = {}

    # Test a limited set of alternative split points.
    # The correct value is not used to choose a crop.

    for fraction in [0.43, 0.50, 0.57]:

        split = round(height * fraction)

        if field == "axis_price":

            region = crop[
                :min(height, split + 1), :
            ]

        else:

            region = crop[
                max(0, split - 1):, :
            ]

        if region.size:

            regions[f"split_{fraction}"] = region

    return regions


def axis_variants(crop):

    channels = {
        "gray": cv2.cvtColor(
            crop, cv2.COLOR_RGB2GRAY
        ),
        "minimum": np.min(crop, axis=2),
        "maximum": np.max(crop, axis=2)
    }

    variants = {}

    for name, channel in channels.items():

        normalized = normalize_text(channel)

        _, otsu = cv2.threshold(
            normalized,
            0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        variants[name] = normalized
        variants[f"{name}_otsu"] = otsu

    return variants


# ============================================================
# 8. CONTROLLED OCR RECOGNITION
# ============================================================

def recognize(image, field, timeframe):

    padded = cv2.copyMakeBorder(
        image,
        16, 16, 16, 16,
        cv2.BORDER_CONSTANT,
        value=255
    )

    whitelist = (
        "0123456789:"
        if field == "countdown"
        else "0123456789.,"
    )

    config = (
        "--psm 7 "
        f"-c tessedit_char_whitelist={whitelist}"
    )

    try:

        raw = pytesseract.image_to_string(
            padded,
            config=config,
            timeout=4
        ).strip()

        error = None

    except Exception as exc:

        raw = ""
        error = str(exc)

    if field == "countdown":

        candidates = timer_candidates(
            raw, timeframe
        )

    else:

        value = parse_price(raw)

        candidates = (
            [{"value": value, "source": "direct"}]
            if value is not None
            else []
        )

    return {
        "raw": raw,
        "candidates": candidates,
        "error": error
    }


# ============================================================
# 9. CANDIDATE AGGREGATION
# ============================================================

def summarize(readings):

    counts = Counter()

    for reading in readings:

        # Count each value once per OCR attempt.
        values = {
            candidate["value"]
            for candidate in reading["candidates"]
        }

        counts.update(values)

    return [
        {
            "value": value,
            "support": support
        }
        for value, support in counts.most_common()
    ]


def matches_expected(candidates, expected):

    if expected is None:
        return False

    return any(
        Decimal(str(item["value"]))
        == Decimal(str(expected))
        for item in candidates
    )


# ============================================================
# 10. RUN TARGETED EXPERIMENT
# ============================================================

reports = []

started = time.perf_counter()

print("=" * 75)
print("STAGE 2B — OHLC AND AXIS PREPROCESSING")
print("=" * 75)

for reference in references:

    filename = reference["file"]

    fields_to_test = next(
        (
            fields
            for key, fields in TEST_CASES.items()
            if key in filename
        ),
        []
    )

    if not fields_to_test:
        continue

    expected = {
        item["field"]: item["expected"]
        for item in reference["fields"]
    }

    timeframe = str(
        expected["timeframe"]
    ).upper()

    path = find_image(filename)

    directory = OUTPUT_DIR / path.stem
    directory.mkdir(parents=True, exist_ok=True)

    image = np.asarray(
        ocr.original.load_image(path.read_bytes())
    )

    print(f"\nSCREENSHOT: {filename}")
    print("-" * 75)

    for field in fields_to_test:

        start = time.perf_counter()

        readings = []

        if field in HEADER_REGIONS:

            crops = header_crops(
                image, field
            )

            for crop_name, crop in crops.items():

                save_image(
                    directory /
                    f"{field}_{crop_name}.png",
                    crop
                )

                variants = header_variants(crop)

                for method, variant in variants.items():

                    save_image(
                        directory /
                        f"{field}_{crop_name}_{method}.png",
                        variant
                    )

                    reading = recognize(
                        variant, field, timeframe
                    )

                    reading["crop"] = crop_name
                    reading["method"] = method

                    readings.append(reading)

        else:

            labels = axis_crops(image)

            for label_name, label in labels.items():

                regions = axis_line_crops(
                    label, field
                )

                for region_name, crop in regions.items():

                    save_image(
                        directory /
                        f"{field}_{label_name}_{region_name}.png",
                        crop
                    )

                    variants = axis_variants(crop)

                    for method, variant in variants.items():

                        reading = recognize(
                            variant, field, timeframe
                        )

                        reading["crop"] = (
                            f"{label_name}_{region_name}"
                        )

                        reading["method"] = method

                        readings.append(reading)

        candidates = summarize(readings)

        expected_value = expected.get(field)

        if field == "countdown":

            expected_value = parse_timer(
                str(expected_value),
                timeframe
            )

        found = matches_expected(
            candidates, expected_value
        )

        elapsed = round(
            time.perf_counter() - start, 2
        )

        print(f"\nField: {field.upper()}")
        print("Expected:", expected.get(field))
        print("Correct candidate found:", found)
        print("OCR attempts:", len(readings))

        for candidate in candidates[:8]:

            print(
                "  Candidate:",
                candidate["value"],
                "| Support:",
                candidate["support"]
            )

        print("Processing seconds:", elapsed)

        reports.append({
            "file": filename,
            "timeframe": timeframe,
            "field": field,
            "expected": expected.get(field),
            "correct_candidate_found": found,
            "candidates": candidates,
            "readings": readings,
            "processing_seconds": elapsed
        })

# ============================================================
# 11. FINAL RESULTS
# ============================================================

recovered = sum(
    item["correct_candidate_found"]
    for item in reports
)

unresolved = len(reports) - recovered

# Four additional candidates were already found
# during Stage 2A. These remain unpromoted.

stage2a_recovered = 4

baseline_correct = 48
evaluated_fields = 59

potential_correct = (
    baseline_correct
    + stage2a_recovered
    + recovered
)

potential_accuracy = (
    potential_correct / evaluated_fields * 100
)

summary = {
    "tested_fields": len(reports),
    "correct_candidates_found": recovered,
    "unresolved_fields": unresolved,
    "stage2a_recovered_candidates": stage2a_recovered,
    "baseline_accuracy": round(48 / 59 * 100, 2),
    "potential_accuracy": round(potential_accuracy, 2),
    "processing_seconds": round(
        time.perf_counter() - started, 2
    ),
    "original_ocr_modified": False,
    "ml_dl_modified": False,
    "strategies_modified": False,
    "candidates_promoted": False,
    "model_ready": False
}

print("\n" + "=" * 75)
print("STAGE 2B — FINAL SUMMARY")
print("=" * 75)

print("Fields investigated:", len(reports))
print("Correct candidates found:", recovered)
print("Remaining unresolved:", unresolved)

print(
    "Potential combined accuracy:",
    f"{potential_accuracy:.2f}%"
)

print(
    "Processing seconds:",
    summary["processing_seconds"]
)

print("\nUNRESOLVED FIELDS")

for item in reports:

    if not item["correct_candidate_found"]:

        print(
            item["file"],
            "|",
            item["field"],
            "| Expected:",
            item["expected"]
        )

print("-" * 75)

print("Original OCR modified: NO")
print("ML/DL modified: NO")
print("Strategies modified: NO")
print("Candidates promoted: NO")
print("Model ready: NO")

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:

    json.dump({
        "stage": "2B",
        "summary": summary,
        "reports": reports
    }, f, indent=2, default=str)

print("\nReport:", OUTPUT_PATH)
print("=" * 75)