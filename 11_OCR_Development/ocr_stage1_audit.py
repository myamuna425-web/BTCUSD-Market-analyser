# ============================================================
# STAGE 1 — OCR RECOGNITION BOTTLENECK AUDIT
# ============================================================

import json
import time
import re
from pathlib import Path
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

OUTPUT_DIR = ROOT / "OCR_Stage1_Audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "Stage1_Audit_Report.json"

FIELDS = ["open", "high", "low", "close"]

PRICE_FIELDS = FIELDS + ["axis_price", "toolbar_price"]

# ============================================================
# 2. LOAD REFERENCE DATA
# ============================================================

with open(REFERENCE_PATH, "r", encoding="utf-8") as f:
    references = json.load(f)

if not isinstance(references, list):
    raise ValueError("Unexpected reference report format.")

# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def find_image(filename):

    stem = re.sub(r"\(\d+\)$", "", Path(filename).stem)

    for folder in [ROOT, SCREENSHOT_DIR]:

        direct = folder / filename

        if direct.exists():
            return direct

        for ext in [".png", ".webp", ".jpg", ".jpeg"]:

            path = folder / (stem + ext)

            if path.exists():
                return path

    raise FileNotFoundError(filename)


def save_image(path, image):

    if image.size == 0:
        return

    if image.ndim == 3:
        image = cv2.cvtColor(
            image, cv2.COLOR_RGB2BGR
        )

    success = cv2.imwrite(str(path), image)

    if not success:
        raise IOError(f"Could not save {path}")


def equal_value(field, a, b):

    if a is None or b is None:
        return False

    try:

        if field in PRICE_FIELDS:

            return (
                Decimal(str(a).replace(",", ""))
                == Decimal(str(b).replace(",", ""))
            )

        if field == "countdown":

            def seconds(value):

                total = 0

                for part in str(value).split(":"):
                    total = total * 60 + int(part)

                return total

            return seconds(a) == seconds(b)

        return str(a).strip().upper() == str(b).strip().upper()

    except Exception:
        return False


def read_text(image, psm=7, numeric=False):

    config = f"--psm {psm}"

    if numeric:
        config += (
            " -c tessedit_char_whitelist=0123456789.,:"
        )

    try:

        return pytesseract.image_to_string(
            image,
            config=config,
            timeout=8
        ).strip()

    except Exception:
        return ""


def parse_prices(text):

    matches = re.findall(
        r"(?<![\d.,])"
        r"(?:\d{1,3}(?:,\d{3})+|\d{4,7})"
        r"\.\d{1,2}(?![\d.,])",
        text
    )

    return [
        float(value.replace(",", ""))
        for value in matches
    ]


# ============================================================
# 4. DYNAMIC HEADER REGION DETECTION
# ============================================================

def detect_header_regions(image, directory):

    rgb = np.asarray(image)

    height, width = rgb.shape[:2]

    # Broad search area rather than individual fixed OHLC boxes.
    x1 = int(width * 0.03)
    x2 = int(width * 0.48)

    y1 = int(height * 0.05)
    y2 = int(height * 0.11)

    header = rgb[y1:y2, x1:x2]

    save_image(
        directory / "header_original.png",
        header
    )

    gray = cv2.cvtColor(
        header, cv2.COLOR_RGB2GRAY
    )

    scale = 4

    enlarged = cv2.resize(
        gray,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC
    )

    normalized = cv2.normalize(
        enlarged, None, 0, 255,
        cv2.NORM_MINMAX
    )

    if np.median(normalized) < 128:
        normalized = 255 - normalized

    save_image(
        directory / "header_enlarged.png",
        normalized
    )

    data = pytesseract.image_to_data(
        normalized,
        config="--psm 11",
        output_type=pytesseract.Output.DICT,
        timeout=10
    )

    tokens = []
    anchors = {}

    annotated = header.copy()

    mapping = {
        "O": "open",
        "H": "high",
        "L": "low",
        "C": "close"
    }

    for i, raw in enumerate(data["text"]):

        text = raw.strip()

        if not text:
            continue

        x = int(data["left"][i] / scale)
        y = int(data["top"][i] / scale)

        w = max(1, int(data["width"][i] / scale))
        h = max(1, int(data["height"][i] / scale))

        confidence = float(data["conf"][i])

        token = {
            "text": text,
            "confidence": confidence,
            "box": [x, y, w, h]
        }

        tokens.append(token)

        cv2.rectangle(
            annotated,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            1
        )

        match = re.match(
            r"^([OHLC])(?=\s|\d|$)",
            text.upper()
        )

        if match:

            field = mapping[match.group(1)]

            if (
                field not in anchors
                or confidence > anchors[field]["confidence"]
            ):
                anchors[field] = token

    save_image(
        directory / "header_detected_boxes.png",
        annotated
    )

    crops = {}

    for index, field in enumerate(FIELDS):

        if field not in anchors:
            continue

        anchor = anchors[field]

        x, y, w, h = anchor["box"]

        next_positions = [
            anchors[name]["box"][0]
            for name in FIELDS[index + 1:]
            if name in anchors
            and anchors[name]["box"][0] > x
        ]

        left = max(0, x - 3)

        right = (
            min(next_positions)
            if next_positions
            else min(
                header.shape[1],
                x + max(w + 10, int(width * 0.065))
            )
        )

        top = max(0, y - 4)

        bottom = min(
            header.shape[0], y + h + 4
        )

        crop = header[top:bottom, left:right]

        if crop.size:

            crops[field] = crop

            save_image(
                directory / f"{field}_dynamic.png",
                crop
            )

    return tokens, anchors, crops


# ============================================================
# 5. DYNAMIC AXIS REGION DETECTION
# ============================================================

def detect_axis_regions(image, directory):

    rgb = np.asarray(image)

    height, width = rgb.shape[:2]

    axis = rgb[
        int(height * 0.05):int(height * 0.89),
        int(width * 0.95):
    ]

    save_image(
        directory / "axis_original.png",
        axis
    )

    r, g, b = cv2.split(
        axis.astype(np.int16)
    )

    red = (r - g > 35) & (r - b > 20)

    green = (g - r > 25) & (g - b > 10)

    mask = (
        (red | green).astype(np.uint8) * 255
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        np.ones((3, 5), np.uint8)
    )

    save_image(
        directory / "axis_colour_mask.png",
        mask
    )

    _, _, stats, _ = (
        cv2.connectedComponentsWithStats(mask)
    )

    labels = []

    annotated = axis.copy()

    for x, y, w, h, area in stats[1:]:

        if w < axis.shape[1] * 0.35:
            continue

        if h < 6 or h > height * 0.08:
            continue

        crop = axis[
            max(0, y - 2):min(axis.shape[0], y + h + 2),
            max(0, x - 2):min(axis.shape[1], x + w + 2)
        ]

        label_id = len(labels)

        save_image(
            directory / f"axis_label_{label_id}.png",
            crop
        )

        cv2.rectangle(
            annotated,
            (x, y),
            (x + w, y + h),
            (255, 255, 0),
            1
        )

        labels.append({
            "id": label_id,
            "box": [
                int(x), int(y),
                int(w), int(h)
            ],
            "area": int(area),
            "crop": crop
        })

    save_image(
        directory / "axis_detected_boxes.png",
        annotated
    )

    return labels


# ============================================================
# 6. RECOGNITION DIAGNOSTICS
# ============================================================

def probe_region(crop, name, directory):

    gray = cv2.cvtColor(
        crop, cv2.COLOR_RGB2GRAY
    )

    enlarged = cv2.resize(
        gray,
        None,
        fx=5,
        fy=5,
        interpolation=cv2.INTER_CUBIC
    )

    normalized = cv2.normalize(
        enlarged, None, 0, 255,
        cv2.NORM_MINMAX
    )

    if np.median(normalized) < 128:
        normalized = 255 - normalized

    _, otsu = cv2.threshold(
        normalized,
        0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    variants = {
        "normalized": normalized,
        "otsu": otsu
    }

    readings = []

    for method, variant in variants.items():

        padded = cv2.copyMakeBorder(
            variant,
            15, 15, 15, 15,
            cv2.BORDER_CONSTANT,
            value=255
        )

        save_image(
            directory / f"{name}_{method}.png",
            padded
        )

        for psm in [7, 13]:

            text = read_text(
                padded,
                psm=psm,
                numeric=True
            )

            readings.append({
                "method": method,
                "psm": psm,
                "raw_text": text,
                "prices": parse_prices(text)
            })

    return readings


# ============================================================
# 7. EXECUTE STAGE 1 AUDIT
# ============================================================

reports = []

print("=" * 75)
print("STAGE 1 — OCR BOTTLENECK AUDIT")
print("=" * 75)

for reference in references:

    start = time.perf_counter()

    filename = reference["file"]

    path = find_image(filename)

    directory = OUTPUT_DIR / path.stem
    directory.mkdir(parents=True, exist_ok=True)

    image = ocr.original.load_image(
        path.read_bytes()
    )

    result = ocr.extract_fields(
        path.read_bytes(),
        use_recovery=True
    )

    actual = result.get("fields", {})

    print(f"\nSCREENSHOT: {filename}")
    print("-" * 75)

    tokens, anchors, crops = detect_header_regions(
        image, directory
    )

    labels = detect_axis_regions(
        image, directory
    )

    axis_probes = []

    for label in labels:

        readings = probe_region(
            label["crop"],
            f"axis_probe_{label['id']}",
            directory
        )

        axis_probes.extend(readings)

    failures = []

    for item in reference["fields"]:

        field = item["field"]
        expected = item["expected"]
        extracted = actual.get(field)

        if (
            "2026-12-05 220511" in filename
            and field == "axis_price"
        ):
            continue

        if expected is None:
            continue

        if equal_value(
            field, expected, extracted
        ):
            continue

        readings = []
        region_found = False

        if field in FIELDS:

            region_found = field in crops

            if region_found:

                readings = probe_region(
                    crops[field],
                    field,
                    directory
                )

        elif field in ["axis_price", "countdown"]:

            region_found = bool(labels)
            readings = axis_probes

        candidate_found = False

        for reading in readings:

            if field in PRICE_FIELDS:

                candidates = reading["prices"]

            elif field == "countdown":

                candidates = re.findall(
                    r"\d{1,2}:\d{2}(?::\d{2})?",
                    reading["raw_text"]
                )

            else:

                candidates = [
                    reading["raw_text"]
                ]

            if any(
                equal_value(field, expected, value)
                for value in candidates
            ):
                candidate_found = True

        if candidate_found:

            diagnosis = "CORRECT_VALUE_FOUND_BY_PROBE"

        elif not region_found:

            diagnosis = "REGION_DETECTION_UNRESOLVED"

        else:

            diagnosis = "RECOGNITION_OR_PREPROCESSING_UNRESOLVED"

        failure = {
            "field": field,
            "expected": expected,
            "extracted": extracted,
            "region_found": region_found,
            "correct_candidate_found": candidate_found,
            "diagnosis": diagnosis,
            "probe_readings": readings
        }

        failures.append(failure)

        print(
            f"{field.upper():<14} | "
            f"Expected: {expected} | "
            f"Actual: {extracted}"
        )

        print(f"  Diagnosis: {diagnosis}")

    reports.append({
        "file": filename,
        "header_tokens": tokens,
        "detected_anchors": anchors,
        "axis_labels": [
            {
                k: v
                for k, v in label.items()
                if k != "crop"
            }
            for label in labels
        ],
        "failures": failures,
        "baseline_readings": result.get("readings", {}),
        "baseline_diagnostics": result.get(
            "final_diagnostics", {}
        ),
        "processing_seconds": round(
            time.perf_counter() - start, 2
        )
    })

# ============================================================
# 8. CONSOLIDATED AUDIT SUMMARY
# ============================================================

all_failures = [
    failure
    for report in reports
    for failure in report["failures"]
]

from collections import Counter

summary = Counter(
    item["diagnosis"]
    for item in all_failures
)

print("\n" + "=" * 75)
print("STAGE 1 — FINAL AUDIT SUMMARY")
print("=" * 75)

print(f"Screenshots audited : {len(reports)}")
print(f"Failed fields       : {len(all_failures)}")

for diagnosis, count in summary.items():
    print(f"{diagnosis:<45}: {count}")

print("-" * 75)

print("Original OCR modified : NO")
print("ML/DL models modified : NO")
print("Strategies modified   : NO")
print("Model ready           : NO")

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:

    json.dump({
        "stage": 1,
        "summary": dict(summary),
        "reports": reports
    }, f, indent=2, default=str)

print("\nReport:", OUTPUT_PATH)
print("Diagnostic images:", OUTPUT_DIR)

print("=" * 75)