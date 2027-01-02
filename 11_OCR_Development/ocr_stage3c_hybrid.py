# ============================================================
# STAGE 3C — HYBRID RECOGNITION AND DIGIT RECOVERY
# ============================================================

import json
import re
import time
from pathlib import Path
from collections import defaultdict
from decimal import Decimal

import cv2
import numpy as np

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path.cwd()

STAGE2A_PATH = (
    ROOT / "OCR_Stage2_Preprocessing" / "Stage2_Report.json"
)

STAGE2B_PATH = (
    ROOT / "OCR_Stage2B_Preprocessing" / "Stage2B_Report.json"
)

STAGE3B_PATH = (
    ROOT / "OCR_Stage3B_Benchmark" / "Stage3B_Report.json"
)

OUTPUT_DIR = ROOT / "OCR_Stage3C_Hybrid"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "Stage3C_Report.json"

TEMPLATE_LOCATIONS = [
    ROOT / "OCR_Digit_Templates.npz",
    ROOT / "OCR_Phase4B_Diagnostics" / "OCR_Digit_Templates.npz"
]

TEMPLATE_WIDTH = 24
TEMPLATE_HEIGHT = 32

MIN_SIMILARITY = 0.85
MIN_MARGIN = 0.015

MAX_CROPS = 6

TF_SECONDS = {
    "15M": 900,
    "1H": 3600,
    "4H": 14400
}

started = time.perf_counter()

print("=" * 75)
print("STAGE 3C — HYBRID RECOGNITION")
print("=" * 75)

# ============================================================
# 2. LOAD PREVIOUS REPORTS
# ============================================================

def load_json(path):

    if not path.exists():
        raise FileNotFoundError(path)

    with open(path, encoding="utf-8") as f:
        return json.load(f)


stage2a = load_json(STAGE2A_PATH)
stage2b = load_json(STAGE2B_PATH)
stage3b = load_json(STAGE3B_PATH)

print("\n--- PREVIOUS RESULTS ---")

print("Stage 2A report: LOADED")
print("Stage 2B report: LOADED")
print("Stage 3B report: LOADED")

unresolved = [
    item
    for item in stage3b["reports"]
    if not item["correct_candidate_found"]
]

print("Remaining unresolved fields:", len(unresolved))

# ============================================================
# 3. NUMERIC PARSING
# ============================================================

def parse_price(text):

    text = str(text).strip().replace(" ", "")

    pattern = (
        r"(?:\d{1,3}(?:,\d{3})+|\d{4,7})"
        r"\.\d{1,2}"
    )

    if not re.fullmatch(pattern, text):
        return None

    try:

        value = Decimal(text.replace(",", ""))

        if value <= 0:
            return None

        return float(value)

    except Exception:

        return None


def parse_countdown(text, timeframe):

    if timeframe not in TF_SECONDS:
        return None

    if isinstance(text, (int, float)):

        if float(text).is_integer():

            seconds = int(text)

            if 0 <= seconds <= TF_SECONDS[timeframe]:
                return seconds

        return None

    text = str(text).strip().replace(" ", "")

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


def normalize_value(value, field, timeframe):

    if value is None:
        return None

    if field == "countdown":

        return parse_countdown(
            value, timeframe
        )

    try:

        number = Decimal(
            str(value).replace(",", "")
        )

        if number.is_finite() and number > 0:
            return float(number)

    except Exception:

        pass

    return None


# ============================================================
# 4. TEMPLATE IMAGE NORMALIZATION
# ============================================================

def normalize_glyph(image):

    image = np.asarray(image)

    image = np.squeeze(image)

    if image.ndim == 3:

        image = cv2.cvtColor(
            image.astype(np.uint8),
            cv2.COLOR_BGR2GRAY
        )

    if image.ndim != 2 or image.size == 0:
        return None

    image = cv2.normalize(
        image.astype(np.float32),
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    _, binary = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Ensure foreground is white.
    if np.count_nonzero(binary) > binary.size / 2:
        binary = 255 - binary

    points = cv2.findNonZero(binary)

    if points is None:
        return None

    x, y, w, h = cv2.boundingRect(points)

    glyph = binary[y:y+h, x:x+w]

    if glyph.size == 0:
        return None

    # Preserve character aspect ratio.

    scale = min(
        (TEMPLATE_WIDTH - 4) / w,
        (TEMPLATE_HEIGHT - 4) / h
    )

    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    glyph = cv2.resize(
        glyph,
        (new_w, new_h),
        interpolation=cv2.INTER_NEAREST
    )

    canvas = np.zeros(
        (TEMPLATE_HEIGHT, TEMPLATE_WIDTH),
        dtype=np.uint8
    )

    x0 = (TEMPLATE_WIDTH - new_w) // 2
    y0 = (TEMPLATE_HEIGHT - new_h) // 2

    canvas[
        y0:y0+new_h,
        x0:x0+new_w
    ] = glyph

    return canvas


# ============================================================
# 5. LOAD EXISTING DIGIT TEMPLATES
# ============================================================

template_path = next(
    (
        path
        for path in TEMPLATE_LOCATIONS
        if path.exists()
    ),
    None
)

if template_path is None:

    raise FileNotFoundError(
        "OCR_Digit_Templates.npz not found"
    )

templates = defaultdict(list)

print("\n--- DIGIT TEMPLATE LIBRARY ---")

# Load only the existing trusted local template file.

with np.load(
    template_path,
    allow_pickle=True
) as library:

    print("Available arrays:", library.files)

    if not {"images", "labels"}.issubset(
        library.files
    ):

        raise RuntimeError(
            "Unexpected template schema. "
            f"Available keys: {library.files}"
        )

    images = library["images"]
    labels = library["labels"]

    if len(images) != len(labels):

        raise RuntimeError(
            "Template image/label count mismatch"
        )

    for image, label in zip(images, labels):

        if isinstance(label, bytes):
            label = label.decode("utf-8")

        label = str(label).strip()

        if label not in "0123456789.,":
            continue

        if len(label) != 1:
            continue

        glyph = normalize_glyph(image)

        if glyph is not None:

            templates[label].append(glyph)

template_count = sum(
    len(items)
    for items in templates.values()
)

for label in sorted(templates):

    print(
        repr(label),
        "| Templates:",
        len(templates[label])
    )

print("Total usable templates:", template_count)

missing_digits = [
    digit
    for digit in "0123456789"
    if digit not in templates
]

if missing_digits:

    raise RuntimeError(
        f"Missing digit templates: {missing_digits}"
    )

# ============================================================
# 6. DIGIT SIMILARITY
# ============================================================

def glyph_similarity(a, b):

    a = a.astype(np.float32) / 255
    b = b.astype(np.float32) / 255

    denominator = (
        np.linalg.norm(a)
        * np.linalg.norm(b)
    )

    if denominator == 0:
        return 0.0

    cosine = float(
        np.sum(a * b) / denominator
    )

    intersection = np.sum(
        (a > 0.5) & (b > 0.5)
    )

    union = np.sum(
        (a > 0.5) | (b > 0.5)
    )

    iou = (
        float(intersection / union)
        if union
        else 0.0
    )

    return 0.7 * cosine + 0.3 * iou


def match_glyph(glyph):

    normalized = normalize_glyph(glyph)

    if normalized is None:
        return []

    scores = []

    for label, samples in templates.items():

        best = max(
            glyph_similarity(normalized, sample)
            for sample in samples
        )

        scores.append({
            "label": label,
            "similarity": float(best)
        })

    return sorted(
        scores,
        key=lambda item: item["similarity"],
        reverse=True
    )


# ============================================================
# 7. CHARACTER SEGMENTATION
# ============================================================

def segment_characters(mask):

    count, labels, stats, _ = (
        cv2.connectedComponentsWithStats(mask)
    )

    height, width = mask.shape

    components = []

    for index in range(1, count):

        x, y, w, h, area = map(
            int, stats[index]
        )

        if area < 3:
            continue

        if h > height * 0.95:
            continue

        if w > width * 0.30:
            continue

        component = np.zeros(
            (h, w),
            dtype=np.uint8
        )

        component[
            labels[y:y+h, x:x+w] == index
        ] = 255

        components.append({
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "area": area,
            "image": component
        })

    components.sort(
        key=lambda item: item["x"]
    )

    return components


# ============================================================
# 8. TARGETED PREPROCESSING
# ============================================================

def create_masks(image):

    image = cv2.resize(
        image,
        None,
        fx=6,
        fy=6,
        interpolation=cv2.INTER_CUBIC
    )

    b, g, r = cv2.split(
        image.astype(np.int16)
    )

    red = np.clip(
        r - np.maximum(g, b),
        0, 255
    ).astype(np.uint8)

    green = np.clip(
        g - np.maximum(r, b),
        0, 255
    ).astype(np.uint8)

    dominant = (
        red
        if red.sum() >= green.sum()
        else green
    )

    channels = {
        "gray": cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        ),
        "maximum": np.max(image, axis=2),
        "colour": dominant
    }

    masks = {}

    for name, channel in channels.items():

        channel = cv2.normalize(
            channel,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        ).astype(np.uint8)

        threshold, mask = cv2.threshold(
            channel,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        for offset in [-20, 0, 20]:

            level = int(
                np.clip(threshold + offset, 0, 255)
            )

            _, binary = cv2.threshold(
                channel,
                level,
                255,
                cv2.THRESH_BINARY
            )

            if np.count_nonzero(binary) > binary.size / 2:

                binary = 255 - binary

            masks[f"{name}_{offset}"] = binary

    return masks


# ============================================================
# 9. DIGIT-LEVEL RECOGNITION
# ============================================================

def recognize_components(components):

    matches = []

    for component in components:

        scores = match_glyph(
            component["image"]
        )

        if not scores:
            continue

        best = scores[0]

        second = (
            scores[1]["similarity"]
            if len(scores) > 1
            else 0.0
        )

        margin = (
            best["similarity"] - second
        )

        matches.append({
            "x": component["x"],
            "y": component["y"],
            "width": component["w"],
            "height": component["h"],
            "label": best["label"],
            "similarity": best["similarity"],
            "margin": margin,
            "alternatives": scores[:3]
        })

    text = "".join(
        item["label"]
        for item in matches
    )

    minimum = min(
        (
            item["similarity"]
            for item in matches
        ),
        default=0
    )

    minimum_margin = min(
        (
            item["margin"]
            for item in matches
        ),
        default=0
    )

    reliable = (
        bool(matches)
        and minimum >= MIN_SIMILARITY
        and minimum_margin >= MIN_MARGIN
    )

    return {
        "text": text,
        "minimum_similarity": minimum,
        "minimum_margin": minimum_margin,
        "passes_template_threshold": reliable,
        "characters": matches
    }


# ============================================================
# 10. LOCATE EXISTING CROPS
# ============================================================

def find_crops(filename, field):

    root = ROOT / "OCR_Stage2B_Preprocessing"

    stem = Path(filename).stem

    normalized = re.sub(
        r"\(\d+\)$", "", stem
    )

    for directory in root.iterdir():

        if not directory.is_dir():
            continue

        name = re.sub(
            r"\(\d+\)$", "", directory.name
        )

        if name != normalized:
            continue

        paths = [
            path
            for path in sorted(
                directory.glob(f"{field}_*.png")
            )
            if re.fullmatch(
                rf"{field}_crop_\d+",
                path.stem
            )
        ]

        return paths[:MAX_CROPS]

    return []


# ============================================================
# 11. TARGETED TEMPLATE EXPERIMENT
# ============================================================

template_reports = []

print("\n--- TARGETED DIGIT RECOVERY ---")

for item in unresolved:

    filename = item["file"]
    field = item["field"]
    timeframe = item["timeframe"]

    print("\nSCREENSHOT:", filename)
    print("FIELD:", field.upper())

    paths = find_crops(
        filename, field
    )

    print("Original crops:", len(paths))

    readings = []
    candidates = defaultdict(list)

    for path in paths:

        image = cv2.imread(
            str(path),
            cv2.IMREAD_COLOR
        )

        if image is None:
            continue

        masks = create_masks(image)

        for method, mask in masks.items():

            components = segment_characters(mask)

            result = recognize_components(
                components
            )

            result["crop"] = path.name
            result["method"] = method

            text = result["text"]

            if field == "countdown":

                value = parse_countdown(
                    text, timeframe
                )

            else:

                value = parse_price(text)

            result["value"] = value

            readings.append(result)

            if value is not None:

                candidates[value].append({
                    "crop": path.name,
                    "method": method,
                    "minimum_similarity": (
                        result["minimum_similarity"]
                    ),
                    "minimum_margin": (
                        result["minimum_margin"]
                    ),
                    "passes_template_threshold": (
                        result["passes_template_threshold"]
                    )
                })

    ranked = []

    for value, evidence in candidates.items():

        ranked.append({
            "value": value,
            "support": len(evidence),
            "threshold_support": sum(
                entry["passes_template_threshold"]
                for entry in evidence
            ),
            "max_minimum_similarity": max(
                entry["minimum_similarity"]
                for entry in evidence
            ),
            "evidence": evidence
        })

    ranked.sort(
        key=lambda entry: (
            entry["threshold_support"],
            entry["support"],
            entry["max_minimum_similarity"]
        ),
        reverse=True
    )

    # Expected values are used only for evaluation.

    expected = normalize_value(
        item["expected"],
        field,
        timeframe
    )

    found = any(
        candidate["value"] == expected
        for candidate in ranked
    )

    threshold_found = any(
        candidate["value"] == expected
        and candidate["threshold_support"] > 0
        for candidate in ranked
    )

    print("Expected:", item["expected"])
    print("Template attempts:", len(readings))
    print("Correct candidate found:", found)
    print("Passed template thresholds:", threshold_found)

    print("\n--- TEMPLATE CANDIDATES ---")

    for candidate in ranked[:10]:

        print(
            "Value:", candidate["value"],
            "| Support:", candidate["support"],
            "| Threshold support:",
            candidate["threshold_support"]
        )

    if not ranked:
        print("No valid complete numeric candidates")

    template_reports.append({
        "file": filename,
        "field": field,
        "timeframe": timeframe,
        "expected": item["expected"],
        "correct_candidate_found": found,
        "threshold_candidate_found": threshold_found,
        "candidates": ranked,
        "readings": readings
    })


# ============================================================
# 12. BUILD HYBRID CANDIDATE POOL
# ============================================================

pool = defaultdict(
    lambda: defaultdict(list)
)

reference_values = {}
invalid_records = []

def add_candidate(
    filename,
    timeframe,
    field,
    candidate,
    engine,
    stage
):

    if isinstance(candidate, dict):

        raw_value = candidate.get("value")

        if raw_value is None:
            raw_value = candidate.get("price")

        if raw_value is None:
            raw_value = candidate.get("seconds")

        if raw_value is None:
            raw_value = candidate.get("timer")

        evidence = candidate

    else:

        raw_value = candidate
        evidence = {"value": candidate}

    value = normalize_value(
        raw_value, field, timeframe
    )

    if value is None:

        invalid_records.append({
            "file": filename,
            "field": field,
            "stage": stage,
            "candidate": evidence
        })

        return

    key = (filename, field)

    pool[key][value].append({
        "engine": engine,
        "stage": stage,
        "evidence": evidence
    })


def register_reference(
    filename,
    field,
    timeframe,
    expected
):

    key = (filename, field)

    reference_values[key] = {
        "timeframe": timeframe,
        "expected": expected
    }

    # Preserve fields with zero candidates.
    pool[key]


# ============================================================
# 13. IMPORT STAGE 2A CANDIDATES
# ============================================================

for item in stage2a["reports"]:

    filename = item["file"]
    timeframe = item["timeframe"]

    mappings = [
        (
            "axis_price",
            "price_candidates",
            "expected_axis_price"
        ),
        (
            "countdown",
            "timer_candidates",
            "expected_countdown"
        )
    ]

    for field, candidate_key, expected_key in mappings:

        # Exclude the known occluded axis price.
        # This exclusion concerns benchmark visibility.

        if (
            "2026-12-05 220511" in filename
            and field == "axis_price"
        ):
            continue

        expected = item.get(expected_key)

        if expected is None:
            continue

        register_reference(
            filename,
            field,
            timeframe,
            expected
        )

        candidates = item.get(
            candidate_key, []
        )

        for candidate in candidates:

            add_candidate(
                filename,
                timeframe,
                field,
                candidate,
                "Tesseract",
                "2A"
            )


# ============================================================
# 14. IMPORT STAGE 2B AND 3B CANDIDATES
# ============================================================

sources = [
    (stage2b["reports"], "Tesseract", "2B"),
    (stage3b["reports"], "PaddleOCR", "3B"),
    (template_reports, "DigitTemplates", "3C")
]

for reports, engine, stage in sources:

    for item in reports:

        filename = item["file"]
        field = item["field"]
        timeframe = item["timeframe"]

        register_reference(
            filename,
            field,
            timeframe,
            item.get("expected")
        )

        for candidate in item.get(
            "candidates", []
        ):

            add_candidate(
                filename,
                timeframe,
                field,
                candidate,
                engine,
                stage
            )


# ============================================================
# 15. CONSOLIDATE RECOGNITION EVIDENCE
# ============================================================

hybrid_reports = []

print("\n" + "=" * 75)
print("HYBRID CANDIDATE POOL")
print("=" * 75)

for (filename, field), values in sorted(
    pool.items()
):

    reference = reference_values[
        (filename, field)
    ]

    timeframe = reference["timeframe"]

    expected = normalize_value(
        reference["expected"],
        field,
        timeframe
    )

    candidates = []

    for value, evidence in values.items():

        engines = sorted({
            entry["engine"]
            for entry in evidence
        })

        stages = sorted({
            entry["stage"]
            for entry in evidence
        })

        candidates.append({
            "value": value,
            "engines": engines,
            "engine_count": len(engines),
            "stages": stages,
            "evidence": evidence
        })

    # Ranking is for inspection only.
    # No candidate is automatically promoted.

    candidates.sort(
        key=lambda entry: (
            entry["engine_count"],
            len(entry["stages"])
        ),
        reverse=True
    )

    correct_found = any(
        candidate["value"] == expected
        for candidate in candidates
    )

    print(
        filename,
        "|", field,
        "| Candidates:", len(candidates),
        "| Correct candidate:", correct_found
    )

    hybrid_reports.append({
        "file": filename,
        "field": field,
        "timeframe": timeframe,
        "expected": reference["expected"],
        "correct_candidate_found": correct_found,
        "candidates": candidates,
        "selected_value": None,
        "validation_status": "PENDING"
    })


# ============================================================
# 16. FINAL SUMMARY
# ============================================================

template_recovered = sum(
    item["correct_candidate_found"]
    for item in template_reports
)

threshold_recovered = sum(
    item["threshold_candidate_found"]
    for item in template_reports
)

previous_correct = int(
    stage3b["summary"]["potential_correct_fields"]
)

evaluated_fields = int(
    stage3b["summary"]["evaluated_fields"]
)

potential_correct = min(
    evaluated_fields,
    previous_correct + template_recovered
)

potential_accuracy = (
    potential_correct / evaluated_fields * 100
)

elapsed = round(
    time.perf_counter() - started, 2
)

summary = {
    "template_library_count": template_count,
    "template_fields_tested": len(template_reports),
    "template_correct_candidates": template_recovered,
    "template_threshold_candidates": threshold_recovered,
    "hybrid_fields": len(hybrid_reports),
    "hybrid_fields_with_candidates": sum(
        bool(item["candidates"])
        for item in hybrid_reports
    ),
    "hybrid_fields_with_correct_candidates": sum(
        item["correct_candidate_found"]
        for item in hybrid_reports
    ),
    "unparsed_candidate_records": len(invalid_records),
    "remaining_unresolved": (
        evaluated_fields - potential_correct
    ),
    "potential_correct_fields": potential_correct,
    "evaluated_fields": evaluated_fields,
    "potential_accuracy": round(
        potential_accuracy, 2
    ),
    "actual_baseline_accuracy": 81.36,
    "processing_seconds": elapsed,
    "original_ocr_modified": False,
    "ml_dl_modified": False,
    "strategies_modified": False,
    "templates_modified": False,
    "candidates_promoted": False,
    "independent_validation": False,
    "model_ready": False
}

print("\n" + "=" * 75)
print("STAGE 3C — FINAL SUMMARY")
print("=" * 75)

print("Digit templates loaded:", template_count)
print("Template fields tested:", len(template_reports))
print("Template correct candidates:", template_recovered)
print("Template threshold candidates:", threshold_recovered)
print("Hybrid fields consolidated:", len(hybrid_reports))

print(
    "Unparsed candidate records:",
    len(invalid_records)
)

print(
    "Remaining unresolved:",
    summary["remaining_unresolved"]
)

print(
    "Potential correct fields:",
    f"{potential_correct}/{evaluated_fields}"
)

print(
    "Potential combined accuracy:",
    f"{potential_accuracy:.2f}%"
)

print("Processing seconds:", elapsed)

print("\n--- REMAINING TEMPLATE FAILURES ---")

for item in template_reports:

    if not item["correct_candidate_found"]:

        print(
            item["file"],
            "|", item["field"],
            "| Expected:", item["expected"]
        )

print("-" * 75)

print("Original OCR modified: NO")
print("ML/DL modified: NO")
print("Strategies modified: NO")
print("Digit templates modified: NO")
print("Candidates promoted: NO")
print("Independent validation: NO")
print("Model ready: NO")

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:

    json.dump({
        "stage": "3C",
        "summary": summary,
        "template_reports": template_reports,
        "hybrid_reports": hybrid_reports,
        "unparsed_candidate_records": invalid_records
    }, f, indent=2, default=str)

print("\nReport:", OUTPUT_PATH)
print("=" * 75)