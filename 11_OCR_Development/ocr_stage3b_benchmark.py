# ============================================================
# STAGE 3B — REAL SCREENSHOT RECOGNITION BENCHMARK
# ============================================================

import json
import re
import time
from pathlib import Path
from collections import defaultdict
from decimal import Decimal

import cv2
import numpy as np
from paddleocr import TextRecognition

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path.cwd()

STAGE2B_DIR = ROOT / "OCR_Stage2B_Preprocessing"

STAGE2B_REPORT = STAGE2B_DIR / "Stage2B_Report.json"

OUTPUT_DIR = ROOT / "OCR_Stage3B_Benchmark"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "Stage3B_Report.json"

MODEL_NAME = "PP-OCRv5_mobile_rec"

BATCH_SIZE = 8

# Limit recognition attempts per field.
MAX_IMAGES_PER_FIELD = 24

TF_SECONDS = {
    "15M": 900,
    "1H": 3600,
    "4H": 14400
}

# ============================================================
# 2. LOAD STAGE 2B RESULTS
# ============================================================

print("=" * 75)
print("STAGE 3B — REAL SCREENSHOT RECOGNITION BENCHMARK")
print("=" * 75)

started = time.perf_counter()

if not STAGE2B_REPORT.exists():

    raise FileNotFoundError(
        f"Missing Stage 2B report: {STAGE2B_REPORT}"
    )

with open(STAGE2B_REPORT, encoding="utf-8") as f:

    stage2b = json.load(f)

unresolved = [
    item
    for item in stage2b["reports"]
    if not item["correct_candidate_found"]
]

print("\nUnresolved fields:", len(unresolved))

for item in unresolved:

    print(
        item["file"],
        "|",
        item["field"]
    )

# ============================================================
# 3. LOAD RECOGNITION MODEL
# ============================================================

print("\n--- MODEL INITIALIZATION ---")

model_start = time.perf_counter()

recognizer = TextRecognition(
    model_name=MODEL_NAME,
    device="cpu"
)

print("Model:", MODEL_NAME)
print("Device: CPU")
print(
    "Loading seconds:",
    round(time.perf_counter() - model_start, 2)
)

# ============================================================
# 4. NUMERIC VALIDATION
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

    text = str(text).strip().replace(" ", "")

    if timeframe not in TF_SECONDS:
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

    if not 0 <= seconds <= TF_SECONDS[timeframe]:
        return None

    return seconds


# ============================================================
# 5. CONTEXT-AWARE CHARACTER CANDIDATES
# ============================================================

CHARACTER_MAP = {
    "O": "0",
    "o": "0",
    "I": "1",
    "l": "1",
    "Z": "2",
    "z": "2",
    "S": "5",
    "s": "5",
    "B": "8"
}


def parse_value(text, field, timeframe):

    if field == "countdown":

        return parse_countdown(
            text, timeframe
        )

    return parse_price(text)


def generate_candidates(text, field, timeframe):

    candidates = []

    raw = str(text).strip().replace(" ", "")

    # Remove an explicit OHLC prefix only when
    # followed by a numeric character.

    prefixes = {
        "open": "O",
        "high": "H",
        "low": "L",
        "close": "C"
    }

    prefix = prefixes.get(field)

    if prefix:

        raw = re.sub(
            rf"^{prefix}(?=\d)",
            "",
            raw,
            flags=re.IGNORECASE
        )

    # Direct recognition candidate.

    direct = parse_value(
        raw, field, timeframe
    )

    if direct is not None:

        candidates.append({
            "value": direct,
            "text": raw,
            "source": "direct"
        })

    # Character correction is provisional.
    # No corrected value is automatically accepted.

    corrected = "".join(
        CHARACTER_MAP.get(char, char)
        for char in raw
    )

    changes = sum(
        a != b
        for a, b in zip(raw, corrected)
    )

    if 0 < changes <= 1:

        value = parse_value(
            corrected, field, timeframe
        )

        if value is not None:

            candidates.append({
                "value": value,
                "text": corrected,
                "source": "character_correction"
            })

    # Recover a missing countdown separator.

    if field == "countdown":

        for candidate_text in {raw, corrected}:

            if not candidate_text.isdigit():
                continue

            formatted = None

            if len(candidate_text) in [3, 4]:

                formatted = (
                    candidate_text[:-2]
                    + ":"
                    + candidate_text[-2:]
                )

            elif len(candidate_text) in [5, 6]:

                formatted = (
                    candidate_text[:-4]
                    + ":"
                    + candidate_text[-4:-2]
                    + ":"
                    + candidate_text[-2:]
                )

            if formatted:

                value = parse_countdown(
                    formatted, timeframe
                )

                if value is not None:

                    candidates.append({
                        "value": value,
                        "text": formatted,
                        "source": "colon_reconstruction"
                    })

    return candidates


# ============================================================
# 6. LOCATE EXISTING STAGE 2B CROPS
# ============================================================

def find_crop_directory(filename):

    stem = Path(filename).stem

    direct = STAGE2B_DIR / stem

    if direct.exists():
        return direct

    normalized = re.sub(
        r"\(\d+\)$", "", stem
    )

    for directory in STAGE2B_DIR.iterdir():

        if not directory.is_dir():
            continue

        candidate = re.sub(
            r"\(\d+\)$", "", directory.name
        )

        if candidate == normalized:

            return directory

    raise FileNotFoundError(
        f"Crop directory not found: {filename}"
    )


def collect_crops(filename, field):

    directory = find_crop_directory(filename)

    files = sorted(
        directory.glob(f"{field}_*.png")
    )

    original = []
    processed = []

    for path in files:

        stem = path.stem

        is_original = bool(
            re.fullmatch(
                rf"{field}_crop_\d+",
                stem
            )
        )

        if field == "countdown":

            is_original = True

        if is_original:

            original.append(path)

        else:

            processed.append(path)

    # Prioritize original crops and distribute
    # remaining attempts across preprocessing families.

    selected = list(original)

    groups = defaultdict(list)

    for path in processed:

        method = re.sub(
            rf"^{field}_crop_\d+_",
            "",
            path.stem
        )

        groups[method].append(path)

    while (
        len(selected) < MAX_IMAGES_PER_FIELD
        and any(groups.values())
    ):

        for method in sorted(groups):

            if groups[method]:

                selected.append(
                    groups[method].pop(0)
                )

            if len(selected) >= MAX_IMAGES_PER_FIELD:
                break

    return selected[:MAX_IMAGES_PER_FIELD]


# ============================================================
# 7. PADDLEOCR IMAGE PREPARATION
# ============================================================

def prepare_image(path):

    image = cv2.imread(
        str(path),
        cv2.IMREAD_COLOR
    )

    if image is None:
        return None

    height, width = image.shape[:2]

    if height < 3 or width < 3:
        return None

    # Preserve aspect ratio.
    # Enlarge small chart text before recognition.

    scale = 48 / height

    new_width = max(
        1, round(width * scale)
    )

    image = cv2.resize(
        image,
        (new_width, 48),
        interpolation=(
            cv2.INTER_CUBIC
            if scale > 1
            else cv2.INTER_AREA
        )
    )

    # Match padding to the crop background.

    edges = np.concatenate([
        image[0, :, :],
        image[-1, :, :],
        image[:, 0, :],
        image[:, -1, :]
    ], axis=0)

    background = tuple(
        int(value)
        for value in np.median(edges, axis=0)
    )

    image = cv2.copyMakeBorder(
        image,
        4, 4, 8, 8,
        cv2.BORDER_CONSTANT,
        value=background
    )

    return image


# ============================================================
# 8. BATCH RECOGNITION
# ============================================================

def recognize_crops(paths, field, timeframe):

    readings = []

    valid_paths = []
    images = []

    for path in paths:

        image = prepare_image(path)

        if image is not None:

            valid_paths.append(path)
            images.append(image)

    for start in range(0, len(images), BATCH_SIZE):

        batch_images = images[
            start:start + BATCH_SIZE
        ]

        batch_paths = valid_paths[
            start:start + BATCH_SIZE
        ]

        try:

            results = list(
                recognizer.predict(
                    input=batch_images,
                    batch_size=len(batch_images)
                )
            )

            if len(results) != len(batch_paths):

                raise RuntimeError(
                    "Recognition result count mismatch"
                )

            for path, result in zip(
                batch_paths, results
            ):

                result_json = result.json

                data = result_json.get(
                    "res", result_json
                )

                text = str(
                    data.get("rec_text", "")
                ).strip()

                confidence = float(
                    data.get("rec_score", 0)
                )

                candidates = generate_candidates(
                    text, field, timeframe
                )

                readings.append({
                    "crop": path.name,
                    "raw": text,
                    "confidence": confidence,
                    "candidates": candidates,
                    "error": None
                })

        except Exception as exc:

            for path in batch_paths:

                readings.append({
                    "crop": path.name,
                    "raw": "",
                    "confidence": None,
                    "candidates": [],
                    "error": repr(exc)
                })

    return readings


# ============================================================
# 9. CANDIDATE SUMMARY
# ============================================================

def summarize_candidates(readings):

    grouped = defaultdict(list)

    for reading in readings:

        for candidate in reading["candidates"]:

            grouped[candidate["value"]].append({
                "crop": reading["crop"],
                "confidence": reading["confidence"],
                "source": candidate["source"],
                "raw": reading["raw"]
            })

    summary = []

    for value, evidence in grouped.items():

        confidences = [
            item["confidence"]
            for item in evidence
            if item["confidence"] is not None
        ]

        direct_support = len({
            item["crop"]
            for item in evidence
            if item["source"] == "direct"
        })

        total_support = len({
            item["crop"]
            for item in evidence
        })

        summary.append({
            "value": value,
            "support": total_support,
            "direct_support": direct_support,
            "max_confidence": round(
                max(confidences), 4
            ) if confidences else None,
            "mean_confidence": round(
                float(np.mean(confidences)), 4
            ) if confidences else None,
            "sources": sorted({
                item["source"]
                for item in evidence
            }),
            "evidence": evidence
        })

    # Display ranking only.
    # Not a final candidate selection policy.

    return sorted(
        summary,
        key=lambda item: (
            item["direct_support"],
            item["support"],
            item["max_confidence"] or 0
        ),
        reverse=True
    )


# ============================================================
# 10. BENCHMARK SCORING
# ============================================================

def expected_value(item):

    field = item["field"]

    if field == "countdown":

        return parse_countdown(
            item["expected"],
            item["timeframe"]
        )

    return float(
        Decimal(
            str(item["expected"]).replace(",", "")
        )
    )


def same_value(a, b):

    if a is None or b is None:
        return False

    return Decimal(str(a)) == Decimal(str(b))


# ============================================================
# 11. REAL SCREENSHOT BENCHMARK
# ============================================================

reports = []

for item in unresolved:

    filename = item["file"]
    field = item["field"]
    timeframe = item["timeframe"]

    print("\n" + "=" * 75)
    print("SCREENSHOT:", filename)
    print("TIMEFRAME:", timeframe)
    print("FIELD:", field.upper())
    print("=" * 75)

    field_start = time.perf_counter()

    try:

        paths = collect_crops(
            filename, field
        )

        if not paths:

            raise RuntimeError(
                "No Stage 2B crop images found"
            )

        print("Selected crops:", len(paths))

        readings = recognize_crops(
            paths, field, timeframe
        )

        candidates = summarize_candidates(
            readings
        )

        # Reference values are used only here,
        # after recognition and candidate generation.

        expected = expected_value(item)

        correct = [
            candidate
            for candidate in candidates
            if same_value(
                candidate["value"], expected
            )
        ]

        direct_found = any(
            candidate["direct_support"] > 0
            for candidate in correct
        )

        candidate_found = bool(correct)

        top_candidate = (
            candidates[0]["value"]
            if candidates
            else None
        )

        top_candidate_correct = same_value(
            top_candidate, expected
        )

        elapsed = round(
            time.perf_counter() - field_start,
            2
        )

        print("Expected:", item["expected"])
        print("Direct recognition found:", direct_found)
        print("Correct candidate found:", candidate_found)
        print("Top candidate correct:", top_candidate_correct)

        print("\n--- RECOGNITION CANDIDATES ---")

        for candidate in candidates[:10]:

            print(
                "Value:", candidate["value"],
                "| Support:", candidate["support"],
                "| Direct:", candidate["direct_support"],
                "| Confidence:", candidate["max_confidence"],
                "| Sources:", candidate["sources"]
            )

        if not candidates:

            print("No valid numeric candidates")

        print("\n--- RAW OCR READINGS ---")

        for reading in readings:

            print(
                reading["crop"],
                "|",
                repr(reading["raw"]),
                "|",
                reading["confidence"]
            )

            if reading["error"]:

                print("ERROR:", reading["error"])

        print("\nProcessing seconds:", elapsed)

        reports.append({
            "file": filename,
            "field": field,
            "timeframe": timeframe,
            "expected": item["expected"],
            "selected_crops": len(paths),
            "direct_recognition_found": direct_found,
            "correct_candidate_found": candidate_found,
            "top_candidate_correct": top_candidate_correct,
            "candidates": candidates,
            "readings": readings,
            "processing_seconds": elapsed,
            "error": None
        })

    except Exception as exc:

        print("FIELD FAILED:", repr(exc))

        reports.append({
            "file": filename,
            "field": field,
            "timeframe": timeframe,
            "expected": item["expected"],
            "direct_recognition_found": False,
            "correct_candidate_found": False,
            "top_candidate_correct": False,
            "candidates": [],
            "readings": [],
            "error": repr(exc)
        })

# ============================================================
# 12. FINAL SUMMARY
# ============================================================

direct_recovered = sum(
    item["direct_recognition_found"]
    for item in reports
)

recovered = sum(
    item["correct_candidate_found"]
    for item in reports
)

top_correct = sum(
    item["top_candidate_correct"]
    for item in reports
)

remaining = len(reports) - recovered

failed_cases = sum(
    item["error"] is not None
    for item in reports
)

baseline_correct = 48
evaluated_fields = 59

stage2a_recovered = int(
    stage2b["summary"]["stage2a_recovered_candidates"]
)

stage2b_recovered = int(
    stage2b["summary"]["correct_candidates_found"]
)

potential_correct = (
    baseline_correct
    + stage2a_recovered
    + stage2b_recovered
    + recovered
)

potential_accuracy = (
    potential_correct / evaluated_fields * 100
)

elapsed = round(
    time.perf_counter() - started, 2
)

summary = {
    "tested_fields": len(reports),
    "direct_recognition_recovered": direct_recovered,
    "correct_candidates_found": recovered,
    "top_candidates_correct": top_correct,
    "remaining_unresolved": remaining,
    "failed_cases": failed_cases,
    "actual_baseline_accuracy": round(
        baseline_correct / evaluated_fields * 100, 2
    ),
    "potential_correct_fields": potential_correct,
    "evaluated_fields": evaluated_fields,
    "potential_accuracy": round(
        potential_accuracy, 2
    ),
    "processing_seconds": elapsed,
    "original_ocr_modified": False,
    "ml_dl_modified": False,
    "strategies_modified": False,
    "candidates_promoted": False,
    "independent_validation": False,
    "model_ready": False
}

print("\n" + "=" * 75)
print("STAGE 3B — FINAL SUMMARY")
print("=" * 75)

print("Fields investigated:", len(reports))
print("Direct recognition recovered:", direct_recovered)
print("Correct candidates found:", recovered)
print("Top candidates correct:", top_correct)
print("Remaining unresolved:", remaining)
print("Failed cases:", failed_cases)

print(
    "Potential correct fields:",
    f"{potential_correct}/{evaluated_fields}"
)

print(
    "Potential combined accuracy:",
    f"{potential_accuracy:.2f}%"
)

print("Processing seconds:", elapsed)

print("\n--- REMAINING UNRESOLVED ---")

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
print("Independent validation: NO")
print("Model ready: NO")

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:

    json.dump({
        "stage": "3B",
        "model": MODEL_NAME,
        "summary": summary,
        "reports": reports
    }, f, indent=2, default=str)

print("\nReport:", OUTPUT_PATH)
print("=" * 75)