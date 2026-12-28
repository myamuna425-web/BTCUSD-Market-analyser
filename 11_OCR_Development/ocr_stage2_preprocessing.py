# ============================================================
# STAGE 2 — INTELLIGENT IMAGE PREPROCESSING
# ============================================================

import json
import re
import time
from pathlib import Path
from decimal import Decimal
from collections import Counter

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

OUTPUT_DIR = ROOT / "OCR_Stage2_Preprocessing"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "Stage2_Report.json"

SCALE = 6

# ============================================================
# 2. LOAD REFERENCES
# ============================================================

with open(REFERENCE_PATH, encoding="utf-8") as f:
    references = json.load(f)


def find_image(filename):

    stem = re.sub(
        r"\(\d+\)$", "", Path(filename).stem
    )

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

    cv2.imwrite(str(path), image)


# ============================================================
# 3. STRICT NUMBER PARSING
# ============================================================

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


def format_timer(seconds):

    if seconds is None:
        return None

    hours, remaining = divmod(seconds, 3600)
    minutes, seconds = divmod(remaining, 60)

    if hours:
        return f"{hours:02}:{minutes:02}:{seconds:02}"

    return f"{minutes:02}:{seconds:02}"


# ============================================================
# 4. DYNAMIC AXIS LABEL DETECTION
# ============================================================

def detect_axis_labels(image, directory):

    rgb = np.asarray(image)

    height, width = rgb.shape[:2]

    x0 = int(width * 0.95)
    y0 = int(height * 0.05)

    axis = rgb[
        y0:int(height * 0.89),
        x0:
    ]

    save_image(
        directory / "axis_original.png",
        axis
    )

    r, g, b = cv2.split(
        axis.astype(np.int16)
    )

    red = (
        (r - g > 30)
        & (r - b > 20)
    )

    green = (
        (g - r > 20)
        & (g - b > 8)
    )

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

    for x, y, w, h, area in stats[1:]:

        if w < axis.shape[1] * 0.35:
            continue

        if h < 6 or h > height * 0.07:
            continue

        crop = axis[
            y:y+h,
            x:x+w
        ].copy()

        if crop.size == 0:
            continue

        label_id = len(labels)

        save_image(
            directory / f"label_{label_id}.png",
            crop
        )

        labels.append({
            "id": label_id,
            "box": [
                int(x + x0),
                int(y + y0),
                int(w),
                int(h)
            ],
            "crop": crop
        })

    return labels


# ============================================================
# 5. ADAPTIVE PREPROCESSING
# ============================================================

def preprocess_variants(crop):

    rgb = crop.astype(np.uint8)

    gray = cv2.cvtColor(
        rgb, cv2.COLOR_RGB2GRAY
    )

    channels = {
        "gray": gray,
        "minimum_channel": np.min(rgb, axis=2),
        "maximum_channel": np.max(rgb, axis=2)
    }

    variants = {}

    for channel_name, channel in channels.items():

        enlarged = cv2.resize(
            channel,
            None,
            fx=SCALE,
            fy=SCALE,
            interpolation=cv2.INTER_CUBIC
        )

        normalized = cv2.normalize(
            enlarged,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        )

        # Test both dark and light text.
        for polarity in ["normal", "inverted"]:

            working = (
                normalized
                if polarity == "normal"
                else 255 - normalized
            )

            _, otsu = cv2.threshold(
                working,
                0,
                255,
                cv2.THRESH_BINARY
                + cv2.THRESH_OTSU
            )

            variants[
                f"{channel_name}_{polarity}"
            ] = working

            variants[
                f"{channel_name}_{polarity}_otsu"
            ] = otsu

    return variants


# ============================================================
# 6. SEPARATE PRICE AND COUNTDOWN
# ============================================================

def split_label(crop):

    height, width = crop.shape[:2]

    if height < 14:

        # Small coloured region may be an isolated
        # price or countdown. Do not assume identity.
        return {
            "single_line": crop
        }

    gray = cv2.cvtColor(
        crop, cv2.COLOR_RGB2GRAY
    ).astype(np.float32)

    # Detect the quiet horizontal gap between lines.
    row_activity = np.std(gray, axis=1)

    lower = max(2, int(height * 0.35))
    upper = min(height - 2, int(height * 0.65))

    if upper > lower:

        split = lower + int(
            np.argmin(row_activity[lower:upper])
        )

    else:
        split = height // 2

    return {
        "price": crop[:split + 1, :],
        "countdown": crop[split:, :]
    }


# ============================================================
# 7. NUMERIC OCR
# ============================================================

def recognize(crop, field, timeframe):

    variants = preprocess_variants(crop)

    readings = []

    for method, image in variants.items():

        # White border improves small text isolation.
        border_value = int(np.median(image))

        padded = cv2.copyMakeBorder(
            image,
            15, 15, 15, 15,
            cv2.BORDER_CONSTANT,
            value=border_value
        )

        for psm in [7, 8]:

            whitelist = (
                "0123456789.,"
                if field == "price"
                else "0123456789:"
            )

            config = (
                f"--psm {psm} "
                f"-c tessedit_char_whitelist={whitelist}"
            )

            try:

                raw = pytesseract.image_to_string(
                    padded,
                    config=config,
                    timeout=5
                ).strip()

                error = None

            except Exception as exc:

                raw = ""
                error = str(exc)

            value = (
                parse_price(raw)
                if field == "price"
                else parse_timer(raw, timeframe)
            )

            readings.append({
                "method": method,
                "psm": psm,
                "raw": raw,
                "value": value,
                "error": error
            })

    return readings


# ============================================================
# 8. CANDIDATE SUMMARY
# ============================================================

def summarize_candidates(readings):

    counts = Counter(
        item["value"]
        for item in readings
        if item["value"] is not None
    )

    return [
        {
            "value": value,
            "support": count
        }
        for value, count in counts.most_common()
    ]


def contains_expected(candidates, expected):

    if expected is None:
        return False

    return any(
        Decimal(str(item["value"]))
        == Decimal(str(expected))
        for item in candidates
    )


# ============================================================
# 9. STAGE 2 EXPERIMENT
# ============================================================

reports = []

started = time.perf_counter()

print("=" * 75)
print("STAGE 2 — INTELLIGENT IMAGE PREPROCESSING")
print("=" * 75)

for reference in references:

    start = time.perf_counter()

    filename = reference["file"]

    expected = {
        item["field"]: item["expected"]
        for item in reference["fields"]
    }

    timeframe = str(
        expected.get("timeframe", "")
    ).upper()

    path = find_image(filename)

    directory = OUTPUT_DIR / path.stem
    directory.mkdir(parents=True, exist_ok=True)

    image = ocr.original.load_image(
        path.read_bytes()
    )

    labels = detect_axis_labels(
        image, directory
    )

    price_readings = []
    timer_readings = []

    print(f"\nSCREENSHOT: {filename}")
    print(f"Timeframe: {timeframe}")
    print(f"Detected labels: {len(labels)}")

    for label in labels:

        label_id = label["id"]

        regions = split_label(label["crop"])

        for region_name, crop in regions.items():

            if crop.size == 0:
                continue

            save_image(
                directory /
                f"label_{label_id}_{region_name}.png",
                crop
            )

            if region_name in ["price", "single_line"]:

                readings = recognize(
                    crop, "price", timeframe
                )

                for item in readings:
                    item["label_id"] = label_id

                price_readings.extend(readings)

            if region_name in ["countdown", "single_line"]:

                readings = recognize(
                    crop, "countdown", timeframe
                )

                for item in readings:
                    item["label_id"] = label_id

                timer_readings.extend(readings)

    price_candidates = summarize_candidates(
        price_readings
    )

    timer_candidates = summarize_candidates(
        timer_readings
    )

    expected_price = expected.get("axis_price")

    expected_timer = parse_timer(
        str(expected.get("countdown")),
        timeframe
    )

    price_found = contains_expected(
        price_candidates,
        expected_price
    )

    timer_found = contains_expected(
        timer_candidates,
        expected_timer
    )

    print("-" * 65)

    print("Expected axis price:", expected_price)
    print("Correct price candidate found:", price_found)

    for item in price_candidates[:5]:
        print(
            "  Price:",
            item["value"],
            "| Support:",
            item["support"]
        )

    print("Expected countdown:", expected.get("countdown"))
    print("Correct timer candidate found:", timer_found)

    for item in timer_candidates[:5]:
        print(
            "  Timer:",
            format_timer(item["value"]),
            "| Support:",
            item["support"]
        )

    elapsed = round(
        time.perf_counter() - start, 2
    )

    print("Processing seconds:", elapsed)

    reports.append({
        "file": filename,
        "timeframe": timeframe,
        "labels": [
            {
                "id": item["id"],
                "box": item["box"]
            }
            for item in labels
        ],
        "expected_axis_price": expected_price,
        "expected_countdown": expected.get("countdown"),
        "price_candidate_found": price_found,
        "timer_candidate_found": timer_found,
        "price_candidates": price_candidates,
        "timer_candidates": timer_candidates,
        "price_readings": price_readings,
        "timer_readings": timer_readings,
        "processing_seconds": elapsed
    })


# ============================================================
# 10. FINAL SUMMARY
# ============================================================

visible_prices = [
    item for item in reports
    if item["expected_axis_price"] is not None
]

visible_timers = [
    item for item in reports
    if item["expected_countdown"] is not None
]

price_hits = sum(
    item["price_candidate_found"]
    for item in visible_prices
)

timer_hits = sum(
    item["timer_candidate_found"]
    for item in visible_timers
)

summary = {
    "screenshots": len(reports),
    "visible_axis_prices": len(visible_prices),
    "correct_axis_candidates_found": price_hits,
    "visible_countdowns": len(visible_timers),
    "correct_countdown_candidates_found": timer_hits,
    "processing_seconds": round(
        time.perf_counter() - started, 2
    ),
    "original_ocr_modified": False,
    "ml_dl_modified": False,
    "strategies_modified": False,
    "model_ready": False
}

print("\n" + "=" * 75)
print("STAGE 2 — FINAL PREPROCESSING SUMMARY")
print("=" * 75)

print(
    f"Axis price candidate coverage: "
    f"{price_hits}/{len(visible_prices)}"
)

print(
    f"Countdown candidate coverage: "
    f"{timer_hits}/{len(visible_timers)}"
)

print("Processing seconds:", summary["processing_seconds"])
print("Original OCR modified: NO")
print("ML/DL modified: NO")
print("Strategies modified: NO")
print("Model ready: NO")

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:

    json.dump({
        "stage": 2,
        "summary": summary,
        "reports": reports
    }, f, indent=2, default=str)

print("\nReport:", OUTPUT_PATH)
print("=" * 75)