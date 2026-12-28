
# ============================================================
# BTCUSD OCR — PHASE 4B
# Custom digit template matching
# ============================================================
# Original OCR and all previous phases preserved.
# No hardcoded expected prices.
# No automatic candidate promotion.
# No ML/DL modifications.
# ============================================================

import argparse
import json
import re
import time
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import pytesseract

import hybrid_ocr_phase1 as phase1


MODULE_VERSION = "3.1.4-PHASE4B"

OUTPUT_DIR = Path("OCR_Phase4B_Diagnostics")

TEMPLATE_WIDTH = 24
TEMPLATE_HEIGHT = 36

SCALE = 6

FIELDS = ("open", "high", "low", "close")

REGIONS = {
    "open":  (225, 54, 282, 75),
    "high":  (294, 54, 350, 75),
    "low":   (359, 54, 416, 75),
    "close": (425, 54, 483, 75),
}

DIGITS = "0123456789"

ALLOWED = DIGITS + ",."

MIN_SIMILARITY = 0.60


# ============================================================
# 1. STRICT PRICE FORMAT
# ============================================================

def parse_price(text):

    text = re.sub(
        r",\s+",
        ",",
        str(text).strip()
    )

    if not re.fullmatch(
        r"[1-9]\d{0,2}(?:,\d{3})+\.\d{1,2}"
        r"|[1-9]\d{3,6}\.\d{1,2}",
        text
    ):

        return None

    try:

        value = float(
            text.replace(",", "")
        )

        if np.isfinite(value) and value > 0:

            return value

    except ValueError:

        pass

    return None


# ============================================================
# 2. IMAGE CHANNELS
# ============================================================

def get_channels(rgb):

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

    return {
        "gray": gray,
        "bright": bright,
        "contrast": contrast
    }


# ============================================================
# 3. PREPARE BINARY CHARACTER IMAGE
# ============================================================

def prepare(source, method="otsu", scale=SCALE):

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

    if method == "adaptive":

        binary = cv2.adaptiveThreshold(
            enlarged,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            -3
        )

    else:

        _, binary = cv2.threshold(
            enlarged,
            0,
            255,
            cv2.THRESH_BINARY
            + cv2.THRESH_OTSU
        )

    # White characters on black background.

    if np.median(binary) > 128:

        binary = 255 - binary

    return binary


# ============================================================
# 4. OCR REFERENCE LABEL
# ============================================================

def read_reference(binary):

    image = 255 - binary

    image = cv2.copyMakeBorder(
        image,
        20, 20, 20, 20,
        cv2.BORDER_CONSTANT,
        value=255
    )

    try:

        text = pytesseract.image_to_string(
            image,
            config=(
                "--oem 3 --psm 7 "
                "-c tessedit_char_whitelist="
                "0123456789.,"
            ),
            timeout=5
        ).strip()

    except Exception:

        return ""

    return re.sub(
        r",\s+",
        ",",
        text
    )


# ============================================================
# 5. CHARACTER SEGMENTATION
# ============================================================

def segment_characters(binary):

    _, _, stats, _ = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    image_h, image_w = binary.shape

    components = []

    for x, y, w, h, area in stats[1:]:

        if area < 8:

            continue

        if h < 3 or w < 2:

            continue

        if h > image_h * 0.90:

            continue

        if w > image_w * 0.25:

            continue

        components.append({
            "x": int(x),
            "y": int(y),
            "w": int(w),
            "h": int(h),
            "area": int(area)
        })

    if not components:

        return []

    max_height = max(
        item["h"]
        for item in components
    )

    components = [
        item for item in components
        if item["h"] >= max_height * 0.12
    ]

    components.sort(
        key=lambda item: item["x"]
    )

    results = []

    for item in components:

        x = item["x"]
        y = item["y"]
        w = item["w"]
        h = item["h"]

        char = binary[
            y:y+h,
            x:x+w
        ]

        results.append({
            **item,
            "image": char.copy()
        })

    return results


# ============================================================
# 6. NORMALIZE CHARACTER SHAPE
# ============================================================

def normalize_character(image):

    points = cv2.findNonZero(image)

    if points is None:

        return None

    x, y, w, h = cv2.boundingRect(
        points
    )

    cropped = image[
        y:y+h,
        x:x+w
    ]

    scale = min(
        (TEMPLATE_WIDTH - 4) / w,
        (TEMPLATE_HEIGHT - 4) / h
    )

    new_w = max(
        1,
        round(w * scale)
    )

    new_h = max(
        1,
        round(h * scale)
    )

    resized = cv2.resize(
        cropped,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    canvas = np.zeros(
        (
            TEMPLATE_HEIGHT,
            TEMPLATE_WIDTH
        ),
        dtype=np.uint8
    )

    left = (
        TEMPLATE_WIDTH - new_w
    ) // 2

    top = (
        TEMPLATE_HEIGHT - new_h
    ) // 2

    canvas[
        top:top+new_h,
        left:left+new_w
    ] = resized

    return canvas


# ============================================================
# 7. COLLECT CLEAN REFERENCE TEMPLATES
# ============================================================

def build_templates(records):

    templates = defaultdict(list)

    accepted = []

    template_dir = (
        OUTPUT_DIR / "templates"
    )

    template_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for record in records:

        image = record["image"]

        result = record["result"]

        fields = result.get(
            "fields", {}
        )

        quality = result.get(
            "quality", {}
        )

        timeframe = fields.get(
            "timeframe",
            "UNKNOWN"
        )

        for field in FIELDS:

            baseline = fields.get(field)

            # Uncertain or missing fields cannot
            # provide reference labels.

            if baseline is None:

                continue

            if quality.get(field) != "agreement":

                continue

            rgb = phase1.crop_region(
                image,
                REGIONS[field]
            )

            channels = get_channels(rgb)

            reference_reads = []

            for channel, source in channels.items():

                for method in [
                    "otsu",
                    "adaptive"
                ]:

                    binary = prepare(
                        source,
                        method
                    )

                    text = read_reference(
                        binary
                    )

                    value = parse_price(
                        text
                    )

                    if value != float(baseline):

                        continue

                    components = (
                        segment_characters(binary)
                    )

                    if len(components) != len(text):

                        continue

                    reference_reads.append({
                        "channel": channel,
                        "method": method,
                        "text": text,
                        "components": components
                    })

            # Require matching OCR evidence from
            # at least two image channels.

            supporting_channels = {
                item["channel"]
                for item in reference_reads
            }

            if len(supporting_channels) < 2:

                continue

            for reading in reference_reads:

                text = reading["text"]

                components = reading[
                    "components"
                ]

                for label, component in zip(
                    text,
                    components
                ):

                    if label not in ALLOWED:

                        continue

                    normalized = (
                        normalize_character(
                            component["image"]
                        )
                    )

                    if normalized is None:

                        continue

                    entry = {
                        "image": normalized,
                        "source": timeframe,
                        "field": field,
                        "channel":
                            reading["channel"],
                        "method":
                            reading["method"]
                    }

                    templates[label].append(
                        entry
                    )

                    filename = (
                        f"digit_{ord(label)}_"
                        f"{len(templates[label])}.png"
                    )

                    cv2.imwrite(
                        str(template_dir / filename),
                        normalized
                    )

            accepted.append({
                "timeframe": timeframe,
                "field": field,
                "baseline": baseline,
                "channels": sorted(
                    supporting_channels
                ),
                "accepted_readings":
                    len(reference_reads)
            })

    return templates, accepted


# ============================================================
# 8. TEMPLATE SIMILARITY
# ============================================================

def similarity(a, b):

    a = a.astype(np.float32) / 255.0

    b = b.astype(np.float32) / 255.0

    denominator = (
        np.linalg.norm(a)
        * np.linalg.norm(b)
    )

    if denominator <= 0:

        return 0.0

    cosine = float(
        np.sum(a * b) / denominator
    )

    a_mask = a > 0.35
    b_mask = b > 0.35

    intersection = np.logical_and(
        a_mask,
        b_mask
    ).sum()

    union = np.logical_or(
        a_mask,
        b_mask
    ).sum()

    iou = (
        intersection / union
        if union
        else 0.0
    )

    return float(
        0.65 * cosine
        + 0.35 * iou
    )


# ============================================================
# 9. MATCH ONE CHARACTER
# ============================================================

def match_character(
    character,
    templates,
    target_timeframe,
    target_field
):

    normalized = normalize_character(
        character
    )

    if normalized is None:

        return []

    matches = []

    for label, entries in templates.items():

        scores = []

        for entry in entries:

            # Never match a target field against
            # templates obtained from itself.

            if (
                entry["source"]
                == target_timeframe
                and entry["field"]
                == target_field
            ):

                continue

            score = similarity(
                normalized,
                entry["image"]
            )

            scores.append(score)

        if scores:

            matches.append({
                "character": label,
                "score": max(scores)
            })

    matches.sort(
        key=lambda item: -item["score"]
    )

    return matches[:3]


# ============================================================
# 10. GENERATE CHARACTER SEQUENCE CANDIDATES
# ============================================================

def generate_sequences(
    matches,
    beam_width=30
):

    beam = [
        ("", 0.0)
    ]

    for options in matches:

        if not options:

            return []

        expanded = []

        for text, score in beam:

            for option in options:

                if option["score"] < MIN_SIMILARITY:

                    continue

                expanded.append((
                    text + option["character"],
                    score + option["score"]
                ))

        expanded.sort(
            key=lambda item: -item[1]
        )

        beam = expanded[:beam_width]

        if not beam:

            return []

    results = []

    for text, total_score in beam:

        value = parse_price(text)

        if value is None:

            continue

        results.append({
            "text": text,
            "value": value,
            "similarity": (
                total_score / len(text)
            )
        })

    return results


# ============================================================
# 11. TARGET FIELD RECOGNITION
# ============================================================

def recognize_field(
    record,
    field,
    templates
):

    image = record["image"]

    fields = record["result"].get(
        "fields", {}
    )

    timeframe = fields.get(
        "timeframe",
        "UNKNOWN"
    )

    directory = (
        OUTPUT_DIR
        / timeframe
        / field
    )

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    x1, y1, x2, y2 = REGIONS[field]

    offsets = [
        (0, 0, 0, 0),
        (-2, 1, 2, -1),
        (-3, 2, 3, -2)
    ]

    diagnostics = []

    candidates = []

    for index, offset in enumerate(offsets):

        dx1, dy1, dx2, dy2 = offset

        region = (
            x1 + dx1,
            y1 + dy1,
            x2 + dx2,
            y2 + dy2
        )

        rgb = phase1.crop_region(
            image,
            region
        )

        channels = get_channels(rgb)

        for channel, source in channels.items():

            for method in [
                "otsu",
                "adaptive"
            ]:

                binary = prepare(
                    source,
                    method
                )

                name = (
                    f"crop{index}_"
                    f"{channel}_{method}"
                )

                cv2.imwrite(
                    str(directory / f"{name}.png"),
                    binary
                )

                components = (
                    segment_characters(binary)
                )

                if not 6 <= len(components) <= 12:

                    diagnostics.append({
                        "method": name,
                        "components":
                            len(components),
                        "status":
                            "segmentation_rejected"
                    })

                    continue

                matches = []

                for component in components:

                    matches.append(
                        match_character(
                            component["image"],
                            templates,
                            timeframe,
                            field
                        )
                    )

                sequences = generate_sequences(
                    matches
                )

                for candidate in sequences:

                    candidates.append({
                        **candidate,
                        "method": name
                    })

                diagnostics.append({
                    "method": name,
                    "components":
                        len(components),
                    "character_matches":
                        matches,
                    "valid_sequences":
                        len(sequences)
                })

    grouped = {}

    for candidate in candidates:

        value = candidate["value"]

        if value not in grouped:

            grouped[value] = {
                "value": value,
                "best_similarity": 0.0,
                "methods": [],
                "texts": []
            }

        entry = grouped[value]

        entry["best_similarity"] = max(
            entry["best_similarity"],
            candidate["similarity"]
        )

        entry["methods"].append(
            candidate["method"]
        )

        entry["texts"].append(
            candidate["text"]
        )

    results = []

    for entry in grouped.values():

        entry["methods"] = sorted(
            set(entry["methods"])
        )

        entry["texts"] = sorted(
            set(entry["texts"])
        )

        entry["method_count"] = len(
            entry["methods"]
        )

        results.append(entry)

    results.sort(
        key=lambda item: (
            -item["best_similarity"],
            -item["method_count"]
        )
    )

    return {
        "timeframe": timeframe,
        "field": field,
        "baseline": fields.get(field),
        "candidates": results,
        "diagnostics": diagnostics,
        "candidate_promotion": False
    }


# ============================================================
# 12. SAVE TEMPLATE LIBRARY
# ============================================================

def save_templates(templates):

    images = []
    labels = []
    sources = []
    fields = []

    for label, entries in templates.items():

        for entry in entries:

            images.append(
                entry["image"]
            )

            labels.append(label)

            sources.append(
                entry["source"]
            )

            fields.append(
                entry["field"]
            )

    if not images:

        return False

    np.savez_compressed(
        OUTPUT_DIR / "OCR_Digit_Templates.npz",
        images=np.stack(images),
        labels=np.asarray(labels),
        sources=np.asarray(sources),
        fields=np.asarray(fields)
    )

    return True


# ============================================================
# 13. MAIN DIAGNOSTIC TEST
# ============================================================

def run_test(images):

    started = time.perf_counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    records = []

    for path in images:

        print(
            "\nLoading:",
            path,
            flush=True
        )

        result = phase1.extract_fields(
            path
        )

        image = phase1.load_image(
            path
        )

        records.append({
            "path": str(path),
            "image": image,
            "result": result
        })

    print("\nBuilding digit templates...")

    templates, accepted = (
        build_templates(records)
    )

    coverage = {
        label: len(templates.get(label, []))
        for label in ALLOWED
    }

    missing_digits = [
        digit for digit in DIGITS
        if not templates.get(digit)
    ]

    missing_characters = [
        char for char in ALLOWED
        if not templates.get(char)
    ]

    print("\n" + "=" * 70)

    print("TEMPLATE LIBRARY COVERAGE")

    print("=" * 70)

    for label, count in coverage.items():

        print(
            f"Character {label!r}: "
            f"{count} templates"
        )

    print(
        "\nMissing digits:",
        missing_digits
    )

    print(
        "Missing characters:",
        missing_characters
    )

    print(
        "Accepted reference fields:",
        len(accepted)
    )

    library_saved = save_templates(
        templates
    )

    results = []

    # Test missing OHLC fields only.
    # The original baseline remains unchanged.

    for record in records:

        fields = record["result"].get(
            "fields", {}
        )

        timeframe = fields.get(
            "timeframe",
            "UNKNOWN"
        )

        for field in FIELDS:

            if fields.get(field) is not None:

                continue

            print(
                f"\nRecognizing "
                f"{timeframe} {field.upper()}...",
                flush=True
            )

            if missing_characters:

                print(
                    "Skipped: incomplete "
                    "character library."
                )

                continue

            result = recognize_field(
                record,
                field,
                templates
            )

            results.append(result)

            print("\nTop candidates:")

            for candidate in result[
                "candidates"
            ][:10]:

                print(
                    f"VALUE={candidate['value']:.2f} "
                    f"SIMILARITY="
                    f"{candidate['best_similarity']:.4f} "
                    f"METHODS="
                    f"{candidate['method_count']}"
                )

            if not result["candidates"]:

                print(
                    "NO VALID CANDIDATES"
                )

    report = {
        "module_version": MODULE_VERSION,
        "template_coverage": coverage,
        "missing_digits": missing_digits,
        "missing_characters":
            missing_characters,
        "accepted_reference_fields":
            accepted,
        "template_library_saved":
            library_saved,
        "recognition_results": results,
        "independent_validation": False,
        "candidate_promotion": False,
        "model_ready": False,
        "processing_seconds": round(
            time.perf_counter() - started,
            2
        )
    }

    report_path = Path(
        "ocr_phase4b_report.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
            default=str
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)

    print("PHASE 4B COMPLETE")

    print(
        "Template library saved:",
        library_saved
    )

    print(
        "Processing seconds:",
        report["processing_seconds"]
    )

    print("Original OCR modified: NO")
    print("Previous phases modified: NO")
    print("ML/DL modified: NO")
    print("Candidate promotion: DISABLED")
    print("Model ready: NO")

    print("Report saved:", report_path)

    print("=" * 70)

    return report


# ============================================================
# 14. EXECUTION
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

    run_test(images)
