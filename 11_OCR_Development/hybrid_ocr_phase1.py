
# ============================================================
# BTCUSD HYBRID OCR — V3.1.1 PHASE 1
# ============================================================
# Corrections:
# 1. Timeframe recognition
# 2. Price-axis extraction
# 3. Countdown recognition
#
# Original OHLC extraction remains unchanged.
# ============================================================

import argparse
import json
import re
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageOps
import io

import hybrid_ocr_v3 as original

MODULE_VERSION = "3.1.1-PHASE1"

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

REFERENCE_WIDTH = 1535
REFERENCE_HEIGHT = 862

TIMEFRAME_REGION = (60, 50, 210, 76)
PRICE_AXIS_REGION = (1468, 48, 1535, 520)

TF_SECONDS = {
    "15M": 900,
    "1H": 3600,
    "4H": 14400,
}


# ============================================================
# 1. IMAGE UTILITIES
# ============================================================

def load_image(image_input):

    if isinstance(image_input, (str, Path)):
        image_input = Path(image_input).read_bytes()

    elif hasattr(image_input, "getvalue"):
        image_input = image_input.getvalue()

    with Image.open(io.BytesIO(image_input)) as src:

        image = ImageOps.exif_transpose(
            src
        ).convert("RGB")

    return image


def crop_region(image, region):

    x1, y1, x2, y2 = region
    w, h = image.size

    return np.array(
        image.crop((
            round(x1 * w / REFERENCE_WIDTH),
            round(y1 * h / REFERENCE_HEIGHT),
            round(x2 * w / REFERENCE_WIDTH),
            round(y2 * h / REFERENCE_HEIGHT),
        ))
    )


def prepare_text(mask):

    resized = cv2.resize(
        mask,
        None,
        fx=6,
        fy=6,
        interpolation=cv2.INTER_CUBIC
    )

    inverted = 255 - resized

    return cv2.copyMakeBorder(
        inverted,
        20, 20, 20, 20,
        cv2.BORDER_CONSTANT,
        value=255
    )


def read_numeric(image, timer=False):

    chars = (
        "0123456789:"
        if timer
        else "0123456789.,"
    )

    try:

        return pytesseract.image_to_string(
            image,
            config=(
                "--oem 3 --psm 7 "
                f"-c tessedit_char_whitelist={chars}"
            ),
            timeout=10
        ).strip()

    except Exception:

        return ""


# ============================================================
# 2. CORRECTED TIMEFRAME RECOGNITION
# ============================================================

def normalize_timeframe(value):

    aliases = {
        "15": "15M",
        "15M": "15M",
        "15MIN": "15M",
        "1H": "1H",
        "60": "1H",
        "4H": "4H",
        "240": "4H",
    }

    return aliases.get(
        str(value).upper().strip()
    )


def parse_timeframe(text):

    pattern = (
        r"BTCUSD(?:\.P)?"
        r"[^A-Za-z0-9]*"
        r"(15MIN|15M|15|1H|4H|60|240)"
        r"\b"
    )

    match = re.search(
        pattern,
        text,
        flags=re.I
    )

    if match:

        return normalize_timeframe(
            match.group(1)
        )

    return None


def extract_timeframe(image):

    region = crop_region(
        image,
        TIMEFRAME_REGION
    )

    gray = cv2.cvtColor(
        region,
        cv2.COLOR_RGB2GRAY
    )

    bright = region.max(
        axis=2
    ).astype(np.uint8)

    readings = []
    candidates = []

    for source in [gray, bright]:

        prepared = cv2.resize(
            source,
            None,
            fx=5,
            fy=5,
            interpolation=cv2.INTER_CUBIC
        )

        prepared = cv2.normalize(
            prepared,
            None,
            0, 255,
            cv2.NORM_MINMAX
        )

        if np.median(prepared) < 128:

            prepared = 255 - prepared

        prepared = cv2.copyMakeBorder(
            prepared,
            15, 15, 15, 15,
            cv2.BORDER_CONSTANT,
            value=255
        )

        try:

            text = pytesseract.image_to_string(
                prepared,
                config="--oem 3 --psm 7",
                timeout=10
            ).strip()

        except Exception:

            text = ""

        readings.append(text)

        timeframe = parse_timeframe(text)

        if timeframe:

            candidates.append(timeframe)

    value, quality = original.consensus(
        candidates
    )

    return value, quality, readings


# ============================================================
# 3. STRICT PRICE PARSING
# ============================================================

def parse_price(text):

    text = str(text).strip()

    # Reject malformed decimal and comma placement.
    # Do not insert or guess missing digits.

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

        value = float(
            text.replace(",", "")
        )

        if np.isfinite(value) and value > 0:

            return value

    except ValueError:

        pass

    return None


# ============================================================
# 4. COUNTDOWN PARSING
# ============================================================

def parse_countdown(text, timeframe):

    text = str(text).strip()

    if timeframe not in TF_SECONDS:

        return None

    # Normalize a missing colon only when
    # the remaining digits form a valid timer.

    if re.fullmatch(r"\d{4}", text):

        text = text[:2] + ":" + text[2:]

    elif re.fullmatch(r"\d{6}", text):

        text = (
            text[:2] + ":" +
            text[2:4] + ":" +
            text[4:]
        )

    if not re.fullmatch(
        r"\d{1,2}:\d{2}(?::\d{2})?",
        text
    ):

        return None

    parts = [
        int(x) for x in text.split(":")
    ]

    if len(parts) == 2:

        minutes, seconds = parts

        if seconds >= 60:

            return None

        total = minutes * 60 + seconds

    else:

        hours, minutes, seconds = parts

        if minutes >= 60 or seconds >= 60:

            return None

        total = (
            hours * 3600 +
            minutes * 60 +
            seconds
        )

    if not 0 <= total <= TF_SECONDS[timeframe]:

        return None

    return total


def format_countdown(seconds):

    if seconds is None:

        return None

    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    if hours:

        return (
            f"{hours:02d}:"
            f"{minutes:02d}:"
            f"{seconds:02d}"
        )

    return f"{minutes:02d}:{seconds:02d}"


# ============================================================
# 5. CLOCK-BASED COUNTDOWN VALIDATION
# ============================================================

def expected_countdown(clock, timezone, timeframe):

    if not clock or timeframe not in TF_SECONDS:

        return None

    try:

        t = datetime.strptime(
            clock,
            "%H:%M:%S"
        )

        local_seconds = (
            t.hour * 3600 +
            t.minute * 60 +
            t.second
        )

        match = re.fullmatch(
            r"UTC([+-])(\d{1,2})(?::(\d{2}))?",
            str(timezone).replace("−", "-"),
            flags=re.I
        )

        if str(timezone).upper() == "UTC":

            offset = 0

        elif match:

            sign = (
                1 if match.group(1) == "+"
                else -1
            )

            hours = int(match.group(2))
            minutes = int(match.group(3) or 0)

            if hours > 14 or minutes >= 60:

                return None

            offset = sign * (
                hours * 3600 + minutes * 60
            )

        else:

            return None

        utc_seconds = (
            local_seconds - offset
        ) % 86400

        duration = TF_SECONDS[timeframe]

        return duration - (
            utc_seconds % duration
        )

    except (ValueError, TypeError):

        return None


# ============================================================
# 6. CORRECTED PRICE-AXIS EXTRACTION
# ============================================================

def extract_price_axis(
    image,
    timeframe,
    close_price,
    clock,
    timezone
):

    axis = crop_region(
        image,
        PRICE_AXIS_REGION
    )

    r, g, b = cv2.split(
        axis.astype(np.int16)
    )

    colored = (
        ((r - g > 35) & (r - b > 20)) |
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

    price_candidates = []
    timer_candidates = []
    raw_readings = []

    expected_timer = expected_countdown(
        clock,
        timezone,
        timeframe
    )

    for x, y, w, h, area in stats[1:]:

        if w < axis.shape[1] * 0.50:

            continue

        if not 18 <= h <= 50:

            continue

        # Include full axis width so the
        # first price digit is not clipped.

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

        for threshold in [140, 150, 165, 175]:

            mask = (
                white >= threshold
            ).astype(np.uint8) * 255

            price_mask = mask[:middle+1, :]
            timer_mask = mask[middle:, :]

            price_text = read_numeric(
                prepare_text(price_mask)
            )

            timer_text = read_numeric(
                prepare_text(timer_mask),
                timer=True
            )

            price = parse_price(price_text)

            timer = parse_countdown(
                timer_text,
                timeframe
            )

            raw_readings.append({
                "threshold": threshold,
                "label_y": int(y),
                "price_text": price_text,
                "timer_text": timer_text,
                "parsed_price": price,
                "parsed_timer_seconds": timer,
            })

            if price is not None:

                # Reject prices inconsistent with
                # the independently extracted close.

                if close_price is not None:

                    tolerance = max(
                        2.0,
                        float(close_price) * 0.0002
                    )

                    if abs(
                        price - float(close_price)
                    ) <= tolerance:

                        price_candidates.append(
                            price
                        )

                else:

                    price_candidates.append(price)

            if timer is not None:

                # Allow small display update delays.
                # Never substitute the calculated timer.

                if expected_timer is not None:

                    if abs(
                        timer - expected_timer
                    ) <= 3:

                        timer_candidates.append(
                            timer
                        )

                else:

                    timer_candidates.append(timer)

    axis_price, price_quality = (
        original.consensus(price_candidates)
    )

    timer_seconds, timer_quality = (
        original.consensus(timer_candidates)
    )

    return {
        "axis_price": axis_price,
        "axis_price_quality": price_quality,
        "countdown": format_countdown(
            timer_seconds
        ),
        "countdown_seconds": timer_seconds,
        "countdown_quality": timer_quality,
        "expected_countdown_seconds": expected_timer,
        "readings": raw_readings,
    }


# ============================================================
# 7. INTEGRATE WITH ORIGINAL OCR
# ============================================================

def extract_fields(image_input):

    if isinstance(image_input, (str, Path)):

        image_bytes = Path(
            image_input
        ).read_bytes()

    elif hasattr(image_input, "getvalue"):

        image_bytes = image_input.getvalue()

    else:

        image_bytes = image_input

    # Original OCR is preserved.
    result = original.extract_fields(
        image_bytes
    )

    fields = result.get("fields", {})
    quality = result.get("quality", {})
    readings = result.get("readings", {})

    if not fields:

        return result

    image = load_image(image_bytes)

    # Preserve original values for comparison.

    baseline = {
        "timeframe": fields.get("timeframe"),
        "axis_price": fields.get("axis_price"),
        "countdown": fields.get("countdown"),
    }

    # Correction 1: Timeframe.

    timeframe, tf_quality, tf_readings = (
        extract_timeframe(image)
    )

    fields["timeframe"] = timeframe
    quality["timeframe"] = tf_quality

    readings["phase1_timeframe"] = tf_readings

    # Corrections 2 and 3: Price and countdown.

    axis = extract_price_axis(
        image=image,
        timeframe=timeframe,
        close_price=fields.get("close"),
        clock=fields.get("clock"),
        timezone=fields.get("timezone"),
    )

    fields["axis_price"] = axis["axis_price"]

    fields["countdown"] = axis["countdown"]

    fields["countdown_seconds"] = (
        axis["countdown_seconds"]
    )

    quality["axis_price"] = (
        axis["axis_price_quality"]
    )

    quality["countdown"] = (
        axis["countdown_quality"]
    )

    readings["phase1_axis"] = axis["readings"]

    fields["candle_status"] = (
        "forming_indicated"
        if axis["countdown"] is not None
        else "unknown"
    )

    # Original warnings remain available for audit.

    result["original_issues"] = list(
        result.get("issues", [])
    )

    result["phase1_baseline"] = baseline

    result["phase1_validation"] = {
        "timeframe_recognized": (
            timeframe in TF_SECONDS
        ),
        "axis_price_recognized": (
            axis["axis_price"] is not None
        ),
        "countdown_recognized": (
            axis["countdown"] is not None
        ),
        "expected_countdown_seconds": (
            axis["expected_countdown_seconds"]
        ),
        "original_ohlc_modified": False,
        "completed_candle_verified": False,
    }

    result["module_version"] = MODULE_VERSION
    result["fields"] = fields
    result["quality"] = quality
    result["readings"] = readings

    # No model inference authorization.

    result["model_ready"] = False
    result["status"] = "review_required"

    return result


# ============================================================
# 8. BATCH PROCESSING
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

    valid = (
        len(results) == 3
        and set(timeframes)
        == {"15M", "1H", "4H"}
    )

    return {
        "module_version": MODULE_VERSION,
        "results": results,
        "timeframes_complete": valid,
        "model_ready": False,
        "status": "review_required",
    }


# ============================================================
# 9. COMMAND LINE TEST
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "images",
        nargs="+"
    )

    parser.add_argument(
        "--output",
        default="ocr_phase1_report.json"
    )

    args = parser.parse_args()

    report = verify_batch(args.images)

    print("=" * 65)
    print("BTCUSD OCR V3.1.1 — PHASE 1")
    print("=" * 65)

    for result in report["results"]:

        fields = result.get("fields", {})
        quality = result.get("quality", {})
        baseline = result.get(
            "phase1_baseline", {}
        )

        print(
            "\nTIMEFRAME:",
            fields.get("timeframe")
        )

        for key in [
            "timeframe",
            "axis_price",
            "countdown"
        ]:

            print(
                f"{key:15} "
                f"OLD={str(baseline.get(key)):12} "
                f"NEW={str(fields.get(key)):12} "
                f"QUALITY={quality.get(key)}"
            )

    print(
        "\nTimeframe batch valid:",
        report["timeframes_complete"]
    )

    print("Original OHLC modified: NO")
    print("Model ready: NO")

    Path(args.output).write_text(
        json.dumps(
            report,
            indent=2,
            default=str
        ),
        encoding="utf-8"
    )

    print("Report saved:", args.output)
