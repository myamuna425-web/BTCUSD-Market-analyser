
"""
BTCUSD RESEARCH APP V3
============================================================
FILE 06: hybrid_ocr_v3.py
VERSION: 3.1.0

Screenshot extraction and historical verification.

Supported timeframes:
    15M, 1H, 4H

Dependencies:
    Pillow
    numpy
    pandas
    opencv-python
    pytesseract
    Tesseract OCR executable

Restrictions:
    - No fabricated prices.
    - No automatic timestamp assumptions.
    - No forming candles used as completed candles.
    - No direct screenshot-based ML/DL inference.
    - No automatic trading.
============================================================
"""

import argparse
import hashlib
import io
import json
import math
import os
import re

from pathlib import Path
from collections import Counter
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
import pandas as pd

from PIL import Image, ImageOps
import pytesseract


# ============================================================
# 01. CONFIGURATION
# ============================================================

MODULE_VERSION = "3.1.0"

REFERENCE_WIDTH = 1535
REFERENCE_HEIGHT = 862

FIELDS = (
    "open",
    "high",
    "low",
    "close",
)

REQUIRED_TIMEFRAMES = (
    "15M",
    "1H",
    "4H",
)

TF_MINUTES = {
    "15M": 15,
    "1H": 60,
    "4H": 240,
}

TF_ALIASES = {
    "15": "15M",
    "15M": "15M",
    "15MIN": "15M",
    "60": "1H",
    "1H": "1H",
    "240": "4H",
    "4H": "4H",
}

REGIONS = {
    "header": (55, 48, 650, 77),
    "toolbar": (45, 5, 860, 43),
    "clock": (1300, 787, 1430, 815),
    "volume_pane": (55, 524, 210, 553),
    "volume_overlay": (55, 117, 200, 145),
    "axis": (1468, 48, 1535, 763),
    "date_axis": (55, 760, 1468, 789),
}

NUM = (
    r"(\d{1,3}(?:,\d{3})+"
    r"(?:\.\d{1,2})?"
    r"|\d{4,7}(?:\.\d{1,2})?)"
    r"(?![\d.,])"
)

MAX_IMAGE_BYTES = 20 * 1024 * 1024

MAX_IMAGE_PIXELS = 25_000_000

OCR_TIMEOUT = 12


class OCRError(RuntimeError):
    """OCR processing error."""


# ============================================================
# 02. TESSERACT CONFIGURATION
# ============================================================

def configure_tesseract():

    configured = os.getenv("TESSERACT_CMD")

    if configured:

        pytesseract.pytesseract.tesseract_cmd = (
            configured
        )

    elif os.name == "nt":

        candidates = [
            Path(
                r"C:\Program Files\Tesseract-OCR\tesseract.exe"
            ),
            Path(
                r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"
            ),
        ]

        for candidate in candidates:

            if candidate.is_file():

                pytesseract.pytesseract.tesseract_cmd = (
                    str(candidate)
                )

                break


configure_tesseract()


def check_tesseract():

    try:

        version = str(
            pytesseract.get_tesseract_version()
        )

        return {
            "available": True,
            "version": version,
            "command": (
                pytesseract.pytesseract.tesseract_cmd
            ),
            "error": None,
        }

    except Exception as exc:

        return {
            "available": False,
            "version": None,
            "command": (
                pytesseract.pytesseract.tesseract_cmd
            ),
            "error": str(exc),
        }


# ============================================================
# 03. IMAGE VALIDATION
# ============================================================

def normalize_image_bytes(image_input):

    if isinstance(image_input, bytes):

        data = image_input

    elif isinstance(image_input, bytearray):

        data = bytes(image_input)

    elif hasattr(image_input, "getvalue"):

        data = image_input.getvalue()

    elif isinstance(image_input, (str, Path)):

        path = Path(image_input)

        if path.stat().st_size > MAX_IMAGE_BYTES:

            raise OCRError(
                "Image exceeds maximum file size."
            )

        data = path.read_bytes()

    else:

        raise OCRError(
            "Unsupported image input type."
        )

    if not data:

        raise OCRError(
            "Empty image input."
        )

    if len(data) > MAX_IMAGE_BYTES:

        raise OCRError(
            "Image exceeds maximum file size."
        )

    return data


def load_image(image_bytes):

    try:

        with Image.open(
            io.BytesIO(image_bytes)
        ) as source:

            if (
                source.width * source.height
                > MAX_IMAGE_PIXELS
            ):

                raise OCRError(
                    "Image dimensions are too large."
                )

            if source.format not in (
                "PNG",
                "JPEG",
                "WEBP",
                "BMP",
            ):

                raise OCRError(
                    "Unsupported image format."
                )

            image = ImageOps.exif_transpose(
                source
            ).convert("RGB")

    except OCRError:

        raise

    except Exception as exc:

        raise OCRError(
            f"Invalid image: {exc}"
        ) from exc

    return image


def validate_layout(image):

    width, height = image.size

    if width < 900 or height < 500:

        raise OCRError(
            "Screenshot resolution is too low."
        )

    ratio = width / height

    if not 1.55 < ratio < 1.95:

        raise OCRError(
            "Unsupported desktop chart layout."
        )

    return {
        "width": width,
        "height": height,
        "aspect_ratio": round(ratio, 4),
        "layout_supported": True,
        "exact_layout_verified": False,
    }


# ============================================================
# 04. RESTRICTED IMAGE REGIONS
# ============================================================

def crop(image, region):

    if region not in REGIONS:

        raise OCRError(
            f"Unknown OCR region: {region}"
        )

    x1, y1, x2, y2 = REGIONS[region]

    width, height = image.size

    box = (
        round(x1 * width / REFERENCE_WIDTH),
        round(y1 * height / REFERENCE_HEIGHT),
        round(x2 * width / REFERENCE_WIDTH),
        round(y2 * height / REFERENCE_HEIGHT),
    )

    return np.asarray(
        image.crop(box)
    )


# ============================================================
# 05. OCR PREPROCESSING
# ============================================================

def variants(array):

    if array.size == 0:

        return

    gray = cv2.cvtColor(
        array,
        cv2.COLOR_RGB2GRAY,
    )

    bright = array.max(
        axis=2
    ).astype("uint8")

    for image in (bright, gray):

        image = cv2.resize(
            image,
            None,
            fx=3,
            fy=3,
            interpolation=cv2.INTER_CUBIC,
        )

        image = cv2.normalize(
            image,
            None,
            0,
            255,
            cv2.NORM_MINMAX,
        )

        if np.median(image) < 128:

            image = 255 - image

        yield image


def read(array, psm=7, errors=None):

    readings = []

    for image in variants(array):

        try:

            text = pytesseract.image_to_string(
                image,
                config=f"--psm {psm}",
                timeout=OCR_TIMEOUT,
            ).strip()

            readings.append(text)

        except Exception as exc:

            readings.append("")

            if errors is not None:

                errors.append(str(exc))

    return readings


# ============================================================
# 06. OCR CONSENSUS
# ============================================================

def consensus(values):

    counts = Counter(
        value
        for value in values
        if value is not None
    )

    if not counts:

        return None, "missing"

    if len(counts) > 1:

        return None, "conflicting"

    value, count = counts.most_common(1)[0]

    quality = (
        "agreement"
        if count >= 2
        else "single_read"
    )

    return value, quality


def price(value):

    try:

        number = float(
            str(value).replace(",", "")
        )

        if math.isfinite(number) and number > 0:

            return number

    except (TypeError, ValueError):

        pass

    return None


def normalize_timeframe(value):

    if value is None:

        return None

    value = str(value).strip().upper()

    return TF_ALIASES.get(value)


# ============================================================
# 07. HEADER FIELD EXTRACTION
# ============================================================

def parse_header(readings):

    output = {}

    quality = {}

    def put(name, values):

        output[name], quality[name] = (
            consensus(values)
        )

    for field, label in zip(
        FIELDS,
        "OHLC",
    ):

        values = []

        label_pattern = (
            "[O0]"
            if label == "O"
            else label
        )

        pattern = (
            r"(?<![A-Za-z0-9])"
            + label_pattern
            + r"\s*[:=]?\s*"
            + NUM
        )

        for text in readings:

            match = re.search(
                pattern,
                text,
                re.I,
            )

            if match:

                values.append(
                    price(match.group(1))
                )

        put(field, values)

    symbols = []

    timeframes = []

    exchanges = []

    for text in readings:

        symbol = re.search(
            r"\bBTCUSD\b",
            text,
            re.I,
        )

        if symbol:

            symbols.append("BTCUSD")

        timeframe = re.search(
            r"BTCUSD(?:\.P)?"
            r"\s*[·. :|]*\s*"
            r"(15min|15m|15|1h|4h|60|240)\b",
            text,
            re.I,
        )

        if timeframe:

            timeframes.append(
                normalize_timeframe(
                    timeframe.group(1)
                )
            )

        exchange = re.search(
            r"\bDelta\b",
            text,
            re.I,
        )

        if exchange:

            exchanges.append("DELTA")

    put("symbol", symbols)

    put("timeframe", timeframes)

    put("exchange", exchanges)

    return output, quality


# ============================================================
# 08. VOLUME EXTRACTION
# ============================================================

def parse_volume(value):

    if value is None:

        return None

    match = re.fullmatch(
        r"(\d+(?:,\d{3})*(?:\.\d+)?)"
        r"\s*([KMB]?)",
        str(value).strip().upper(),
    )

    if not match:

        return None

    number = float(
        match.group(1).replace(",", "")
    )

    multiplier = {
        "": 1,
        "K": 1_000,
        "M": 1_000_000,
        "B": 1_000_000_000,
    }[match.group(2)]

    result = number * multiplier

    if not math.isfinite(result):

        return None

    return result


def extract_volume(readings):

    values = []

    for region in (
        "volume_pane",
        "volume_overlay",
    ):

        for text in readings.get(region, []):

            match = re.search(
                r"\bVol(?:ume)?"
                r"\s*[:=]?\s*"
                r"(\d[\d,.]*\s*[KMB]?)",
                text,
                re.I,
            )

            if match:

                value = (
                    match.group(1)
                    .upper()
                    .replace(" ", "")
                )

                if parse_volume(value) is not None:

                    values.append(value)

    return consensus(values)


# ============================================================
# 09. CLOCK AND TIMEZONE EXTRACTION
# ============================================================

def parse_clock(value):

    if value is None:

        return None

    try:

        return datetime.strptime(
            value,
            "%H:%M:%S",
        ).time()

    except ValueError:

        return None


def parse_timezone(value):

    if value is None:

        return None

    value = (
        str(value)
        .upper()
        .replace(" ", "")
        .replace("−", "-")
    )

    if value == "UTC":

        return timezone.utc

    match = re.fullmatch(
        r"UTC([+-])(\d{1,2})(?::(\d{2}))?",
        value,
    )

    if not match:

        return None

    sign = (
        1
        if match.group(1) == "+"
        else -1
    )

    hours = int(match.group(2))

    minutes = int(
        match.group(3) or 0
    )

    if hours > 14 or minutes >= 60:

        return None

    if hours == 14 and minutes != 0:

        return None

    return timezone(
        sign * timedelta(
            hours=hours,
            minutes=minutes,
        )
    )


def extract_clock(readings):

    clocks = []

    zones = []

    for text in readings:

        match = re.search(
            r"\b(\d{2}:\d{2}:\d{2})\b",
            text,
        )

        if match:

            value = match.group(1)

            if parse_clock(value) is not None:

                clocks.append(value)

        match = re.search(
            r"\b(UTC(?:\s*[+\-−]"
            r"\s*\d{1,2}(?::\d{2})?)?)",
            text,
            re.I,
        )

        if match:

            value = (
                match.group(1)
                .upper()
                .replace(" ", "")
                .replace("−", "-")
            )

            if parse_timezone(value) is not None:

                zones.append(value)

    clock, clock_quality = consensus(clocks)

    zone, zone_quality = consensus(zones)

    return {
        "clock": clock,
        "timezone": zone,
        "clock_quality": clock_quality,
        "timezone_quality": zone_quality,
    }


# ============================================================
# 10. COUNTDOWN EXTRACTION
# ============================================================

def countdown_seconds(value):

    if value is None:

        return None

    try:

        parts = [
            int(part)
            for part in str(value).split(":")
        ]

    except ValueError:

        return None

    if len(parts) == 2:

        minutes, seconds = parts

        if not (
            minutes >= 0
            and 0 <= seconds < 60
        ):

            return None

        return minutes * 60 + seconds

    if len(parts) == 3:

        hours, minutes, seconds = parts

        if not (
            hours >= 0
            and 0 <= minutes < 60
            and 0 <= seconds < 60
        ):

            return None

        return (
            hours * 3600
            + minutes * 60
            + seconds
        )

    return None


def validate_countdown(value, timeframe):

    seconds = countdown_seconds(value)

    if seconds is None:

        return False

    if timeframe not in TF_MINUTES:

        return False

    return (
        0 <= seconds
        <= TF_MINUTES[timeframe] * 60
    )


# ============================================================
# 11. COLORED AXIS LABEL EXTRACTION
# ============================================================

def extract_colored_axis(image, errors):

    array = crop(
        image,
        "axis",
    )

    red, green, blue = cv2.split(array)

    red_int = red.astype(np.int32)

    green_int = green.astype(np.int32)

    mask = (
        (
            (red_int - green_int > 35)
            |
            (green_int - red_int > 35)
        )
        &
        (np.maximum(red, green) > 110)
    )

    _, _, stats, _ = (
        cv2.connectedComponentsWithStats(
            mask.astype("uint8")
        )
    )

    candidates = []

    for x, y, width, height, area in stats[1:]:

        if (
            width >= array.shape[1] * 0.55
            and height >= 8
            and area >= width * height * 0.45
        ):

            candidates.append(
                (int(area), x, y, width, height)
            )

    candidates.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    readings = []

    # Bound the number of OCR calls.
    for _, x, y, width, height in candidates[:3]:

        region = array[
            max(0, y - 2):y + height + 2,
            max(0, x - 2):x + width + 2,
        ]

        readings.extend(
            read(
                region,
                psm=6,
                errors=errors,
            )
        )

    return readings


# ============================================================
# 12. OHLC GEOMETRY
# ============================================================

def validate_ohlc(ohlc):

    if not all(
        field in ohlc
        for field in FIELDS
    ):

        return False

    try:

        o, h, l, c = (
            float(ohlc[field])
            for field in FIELDS
        )

    except (TypeError, ValueError):

        return False

    if not all(
        math.isfinite(value) and value > 0
        for value in (o, h, l, c)
    ):

        return False

    return (
        l <= min(o, c)
        <= max(o, c) <= h
    )


# ============================================================
# 13. CROSSHAIR DETECTION
# ============================================================

def inspect_crosshair(
    image,
    date_readings,
):

    cursor_dates = [
        text
        for text in date_readings
        if re.search(
            r"\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\b",
            text,
            re.I,
        )
    ]

    gray = cv2.cvtColor(
        np.asarray(image),
        cv2.COLOR_RGB2GRAY,
    )

    roi = gray[
        int(image.height * 0.09):
        int(image.height * 0.88),

        int(image.width * 0.04):
        int(image.width * 0.95),
    ]

    bright = (
        (roi > 100)
        &
        (roi < 200)
    )

    horizontal_score = float(
        bright.mean(axis=1).max()
    )

    vertical_score = float(
        bright.mean(axis=0).max()
    )

    suspected = (
        bool(cursor_dates)
        or horizontal_score > 0.22
        or vertical_score > 0.28
    )

    return {
        "status": (
            "suspected"
            if suspected
            else "not_established"
        ),
        "cursor_date_text": cursor_dates,
        "horizontal_score": horizontal_score,
        "vertical_score": vertical_score,
    }


# ============================================================
# 14. STANDARD ERROR RESPONSE
# ============================================================

def error_response(status, message):

    return {
        "module_version": MODULE_VERSION,
        "status": status,
        "ohlc": {},
        "fields": {},
        "quality": {},
        "uncertain": list(FIELDS),
        "issues": [str(message)],
        "readings": {},
        "model_ready": False,
    }


# ============================================================
# 15. COMPLETE SCREENSHOT EXTRACTION
# ============================================================

def extract_fields(image_input):

    try:

        image_bytes = normalize_image_bytes(
            image_input
        )

        image = load_image(image_bytes)

        layout = validate_layout(image)

    except Exception as exc:

        return error_response(
            "invalid_image",
            exc,
        )

    tesseract = check_tesseract()

    if not tesseract["available"]:

        return error_response(
            "ocr_unavailable",
            tesseract["error"],
        )

    issues = []

    errors = []

    readings = {}

    # The axis is handled separately through
    # colored-label detection.
    for region in REGIONS:

        if region == "axis":

            continue

        psm = (
            6
            if region == "date_axis"
            else 7
        )

        readings[region] = read(
            crop(image, region),
            psm=psm,
            errors=errors,
        )

    output, quality = parse_header(
        readings["header"]
    )

    def put(name, values):

        output[name], quality[name] = (
            consensus(values)
        )

    # Toolbar symbol fallback.
    if output["symbol"] is None:

        if quality["symbol"] == "missing":

            put(
                "symbol",
                [
                    "BTCUSD"
                    for text in readings["toolbar"]
                    if re.search(
                        r"\bBTCUSD\b",
                        text,
                        re.I,
                    )
                ],
            )

    put(
        "toolbar_price",
        [
            price(match.group(1))
            for text in readings["toolbar"]
            if (
                match := re.search(
                    r"\$\s*" + NUM,
                    text,
                )
            )
        ],
    )

    # Volume.
    volume, volume_quality = extract_volume(
        readings
    )

    output["volume_display"] = volume

    output["volume_approx"] = parse_volume(
        volume
    )

    output["volume_exact_verified"] = False

    quality["volume_display"] = (
        volume_quality
    )

    # Clock and timezone.
    clock = extract_clock(
        readings["clock"]
    )

    output["clock"] = clock["clock"]

    output["timezone"] = clock["timezone"]

    quality["clock"] = (
        clock["clock_quality"]
    )

    quality["timezone"] = (
        clock["timezone_quality"]
    )

    # Colored price axis.
    axis_readings = extract_colored_axis(
        image,
        errors,
    )

    readings["colored_axis"] = (
        axis_readings
    )

    put(
        "axis_price",
        [
            price(match.group(1))
            for text in axis_readings
            if (
                match := re.search(
                    NUM,
                    text,
                )
            )
        ],
    )

    put(
        "countdown",
        [
            match.group(1)
            for text in axis_readings
            if (
                match := re.search(
                    r"\b(\d{1,3}:\d{2}"
                    r"(?::\d{2})?)\b",
                    text,
                )
            )
        ],
    )

    output["countdown_seconds"] = (
        countdown_seconds(
            output["countdown"]
        )
    )

    output["countdown_valid"] = (
        validate_countdown(
            output["countdown"],
            output["timeframe"],
        )
    )

    if output["countdown_valid"]:

        output["candle_status"] = (
            "forming_indicated"
        )

    else:

        output["candle_status"] = "unknown"

    # Visible toolbar text is not proof
    # of the selected price mode.
    output["price_mode"] = (
        "traded_visible"
        if any(
            re.search(
                r"Traded\s*Price",
                text,
                re.I,
            )
            for text in readings["toolbar"]
        )
        else "unknown"
    )

    output["price_mode_verified"] = False

    # Crosshair.
    crosshair = inspect_crosshair(
        image,
        readings["date_axis"],
    )

    output["crosshair_status"] = (
        crosshair["status"]
    )

    output["cursor_date_text"] = (
        crosshair["cursor_date_text"]
    )

    if crosshair["status"] == "suspected":

        issues.append(
            "Possible crosshair: retake with "
            "cursor outside the chart."
        )

    ohlc = {
        field: output[field]
        for field in FIELDS
        if output.get(field) is not None
    }

    geometry_valid = validate_ohlc(ohlc)

    if not geometry_valid:

        issues.append(
            "Missing or invalid OHLC geometry."
        )

    uncertain = [
        field
        for field in FIELDS
        if quality.get(field) != "agreement"
    ]

    if uncertain:

        issues.append(
            "OHLC requires review: "
            + ", ".join(uncertain)
        )

    if output["symbol"] != "BTCUSD":

        issues.append(
            "BTCUSD symbol not confirmed."
        )

    if output["timeframe"] not in REQUIRED_TIMEFRAMES:

        issues.append(
            "Required timeframe not recognized."
        )

    if output["exchange"] != "DELTA":

        issues.append(
            "Delta exchange label not confirmed."
        )

    if output["volume_approx"] is None:

        issues.append(
            "Volume not recognized."
        )

    if output["clock"] is None:

        issues.append(
            "Chart clock not recognized."
        )

    if output["timezone"] is None:

        issues.append(
            "Chart timezone not recognized."
        )

    if (
        output["countdown"] is not None
        and not output["countdown_valid"]
    ):

        issues.append(
            "Countdown inconsistent with timeframe."
        )

    close = output.get("close")

    axis_price = output.get("axis_price")

    if close is not None and axis_price is not None:

        tolerance = max(
            2.0,
            close * 0.0002,
        )

        if abs(close - axis_price) > tolerance:

            issues.append(
                "Close and axis price differ; "
                "candle identity uncertain."
            )

    if output["candle_status"] == "forming_indicated":

        issues.append(
            "Forming candle detected. "
            "Do not use as completed candle."
        )

    if errors:

        issues.append(
            "One or more OCR passes failed."
        )

    output["capture_timestamp"] = None

    output["candle_timestamp"] = None

    issues.append(
        "Full capture date and candle identity "
        "require independent confirmation."
    )

    return {
        "module_version": MODULE_VERSION,
        "status": "review_required",
        "image_sha256": hashlib.sha256(
            image_bytes
        ).hexdigest(),
        "layout": layout,
        "ohlc": ohlc,
        "fields": output,
        "quality": quality,
        "uncertain": uncertain,
        "ohlc_geometry_valid": geometry_valid,
        "crosshair": crosshair,
        "issues": issues,
        "ocr_errors": errors,
        "readings": readings,
        "model_ready": False,
    }


# ============================================================
# 16. BATCH VALIDATION
# ============================================================

def validate_batch_results(results):

    issues = []

    by_timeframe = {}

    if len(results) != 3:

        issues.append(
            "Exactly three screenshots are required."
        )

    hashes = []

    for index, result in enumerate(results):

        fields = result.get(
            "fields",
            {},
        )

        timeframe = fields.get(
            "timeframe"
        )

        image_hash = result.get(
            "image_sha256"
        )

        if image_hash:

            hashes.append(image_hash)

        if timeframe not in REQUIRED_TIMEFRAMES:

            issues.append(
                f"Image {index + 1}: "
                "unrecognized timeframe."
            )

            continue

        if timeframe in by_timeframe:

            issues.append(
                f"Duplicate timeframe: {timeframe}"
            )

            continue

        by_timeframe[timeframe] = result

    if len(hashes) != len(set(hashes)):

        issues.append(
            "Duplicate screenshot detected."
        )

    missing = [
        timeframe
        for timeframe in REQUIRED_TIMEFRAMES
        if timeframe not in by_timeframe
    ]

    if missing:

        issues.append(
            "Missing timeframes: "
            + ", ".join(missing)
        )

    timeframe_complete = (
        len(results) == 3
        and not issues
        and not missing
    )

    extraction_complete = (
        timeframe_complete
        and all(
            result.get(
                "ohlc_geometry_valid",
                False,
            )
            and not result.get("uncertain")
            and result.get("fields", {}).get(
                "symbol"
            ) == "BTCUSD"
            and result.get("fields", {}).get(
                "exchange"
            ) == "DELTA"
            for result in results
        )
    )

    return {
        "module_version": MODULE_VERSION,
        "status": (
            "review_required"
            if timeframe_complete
            else "invalid_batch"
        ),
        "results": results,
        "by_timeframe": by_timeframe,
        "timeframes_complete": timeframe_complete,
        "extraction_complete": extraction_complete,
        "missing_timeframes": missing,
        "issues": issues,
        "historical_verification_complete": False,
        "model_ready": False,
    }


def verify_batch(images):

    images = list(images)

    if len(images) != 3:

        return validate_batch_results([])

    results = [
        extract_fields(image)
        for image in images
    ]

    return validate_batch_results(results)


# ============================================================
# 17. SHARED CAPTURE DATE RESOLUTION
# ============================================================

def resolve_capture_timestamp(
    fields,
    confirmed_local_date,
):

    """
    A chart clock contains time, not full date.

    The date must be independently confirmed.
    No current-date assumption is permitted.
    """

    clock = parse_clock(
        fields.get("clock")
    )

    zone = parse_timezone(
        fields.get("timezone")
    )

    if clock is None or zone is None:

        raise OCRError(
            "Valid chart clock and timezone required."
        )

    try:

        date = datetime.strptime(
            str(confirmed_local_date),
            "%Y-%m-%d",
        ).date()

    except ValueError as exc:

        raise OCRError(
            "Confirmed date must use YYYY-MM-DD."
        ) from exc

    local_timestamp = datetime.combine(
        date,
        clock,
        tzinfo=zone,
    )

    return pd.Timestamp(
        local_timestamp.astimezone(
            timezone.utc
        )
    )


def get_candle_boundaries(
    capture_timestamp,
    timeframe,
):

    if timeframe not in TF_MINUTES:

        raise OCRError(
            "Unsupported timeframe."
        )

    timestamp = pd.Timestamp(
        capture_timestamp
    )

    if pd.isna(timestamp):

        raise OCRError(
            "Missing capture timestamp."
        )

    if timestamp.tzinfo is None:

        raise OCRError(
            "Timezone-aware timestamp required."
        )

    timestamp = timestamp.tz_convert(
        "UTC"
    )

    minutes = TF_MINUTES[timeframe]

    current_open = timestamp.floor(
        f"{minutes}min"
    )

    duration = pd.Timedelta(
        minutes=minutes
    )

    return {
        "capture_timestamp": timestamp.isoformat(),
        "forming_candle_open": (
            current_open.isoformat()
        ),
        "forming_candle_close": (
            current_open + duration
        ).isoformat(),
        "last_completed_open": (
            current_open - duration
        ).isoformat(),
        "last_completed_close": (
            current_open.isoformat()
        ),
    }


def resolve_batch_capture(
    batch,
    confirmed_local_date,
    max_spread_seconds=120,
):

    if not batch.get(
        "timeframes_complete",
        False,
    ):

        raise OCRError(
            "Complete screenshot batch required."
        )

    timestamps = {}

    boundaries = {}

    for timeframe in REQUIRED_TIMEFRAMES:

        fields = batch[
            "by_timeframe"
        ][timeframe]["fields"]

        timestamp = resolve_capture_timestamp(
            fields,
            confirmed_local_date,
        )

        timestamps[timeframe] = timestamp

        boundaries[timeframe] = (
            get_candle_boundaries(
                timestamp,
                timeframe,
            )
        )

    earliest = min(
        timestamps.values()
    )

    latest = max(
        timestamps.values()
    )

    spread = (
        latest - earliest
    ).total_seconds()

    # Conservative common analysis time:
    # never use candles closed after the
    # earliest screenshot capture.
    decision_time = earliest.floor(
        "15min"
    )

    return {
        "capture_times_utc": {
            key: value.isoformat()
            for key, value in timestamps.items()
        },
        "capture_spread_seconds": spread,
        "capture_spread_valid": (
            spread <= max_spread_seconds
        ),
        "same_local_date_assumed": True,
        "decision_time": (
            decision_time.isoformat()
        ),
        "boundaries": boundaries,
        "timestamp_resolution_only": True,
        "candle_identity_verified": False,
        "model_ready": False,
    }


# ============================================================
# 18. HISTORICAL CANDLE COMPARISON
# ============================================================

def compare_completed_candle(
    screenshot_result,
    historical_candle,
    confirmed_candle_open,
    capture_timestamp,
    candle_identity_confirmed=False,
    traded_price_confirmed=False,
    tolerance=0.1,
):

    """
    Compare a confirmed completed screenshot
    candle with an independently sourced candle.

    Historical candle contract:
        time, open, high, low, close

    The time field represents candle OPEN time.
    """

    fields = screenshot_result.get(
        "fields",
        {},
    )

    timeframe = fields.get(
        "timeframe"
    )

    if timeframe not in TF_MINUTES:

        raise OCRError(
            "Screenshot timeframe unavailable."
        )

    if fields.get(
        "candle_status"
    ) == "forming_indicated":

        raise OCRError(
            "Forming screenshot candle cannot "
            "be verified as completed."
        )

    if not candle_identity_confirmed:

        raise OCRError(
            "Independent candle identity "
            "confirmation required."
        )

    if not traded_price_confirmed:

        raise OCRError(
            "Traded-price mode confirmation required."
        )

    if screenshot_result.get("uncertain"):

        raise OCRError(
            "Uncertain OHLC extraction."
        )

    screenshot_ohlc = screenshot_result.get(
        "ohlc",
        {},
    )

    if not validate_ohlc(screenshot_ohlc):

        raise OCRError(
            "Invalid screenshot OHLC."
        )

    if not validate_ohlc(historical_candle):

        raise OCRError(
            "Invalid historical OHLC."
        )

    screenshot_time = pd.Timestamp(
        confirmed_candle_open
    )

    historical_time = pd.Timestamp(
        historical_candle["time"]
    )

    capture_time = pd.Timestamp(
        capture_timestamp
    )

    for timestamp in (
        screenshot_time,
        historical_time,
        capture_time,
    ):

        if (
            pd.isna(timestamp)
            or timestamp.tzinfo is None
        ):

            raise OCRError(
                "Valid timezone-aware timestamps required."
            )

    screenshot_time = (
        screenshot_time.tz_convert("UTC")
    )

    historical_time = (
        historical_time.tz_convert("UTC")
    )

    capture_time = (
        capture_time.tz_convert("UTC")
    )

    duration = pd.Timedelta(
        minutes=TF_MINUTES[timeframe]
    )

    if screenshot_time != screenshot_time.floor(
        f"{TF_MINUTES[timeframe]}min"
    ):

        raise OCRError(
            "Candle open is not timeframe-aligned."
        )

    if screenshot_time + duration > capture_time:

        raise OCRError(
            "Candle was not completed at capture."
        )

    if screenshot_time != historical_time:

        raise OCRError(
            "Historical candle timestamp mismatch."
        )

    tolerance = float(tolerance)

    if not math.isfinite(tolerance) or tolerance < 0:

        raise OCRError(
            "Invalid price tolerance."
        )

    comparisons = {}

    for field in FIELDS:

        observed = float(
            screenshot_ohlc[field]
        )

        reference = float(
            historical_candle[field]
        )

        difference = abs(
            observed - reference
        )

        comparisons[field] = {
            "screenshot": observed,
            "historical": reference,
            "absolute_difference": difference,
            "matched": (
                difference <= tolerance
            ),
        }

    matched = all(
        item["matched"]
        for item in comparisons.values()
    )

    return {
        "timeframe": timeframe,
        "candle_open": (
            screenshot_time.isoformat()
        ),
        "candle_close": (
            screenshot_time + duration
        ).isoformat(),
        "comparisons": comparisons,
        "price_tolerance": tolerance,
        "ohlc_matched": matched,
        "volume_verified": False,
        "completed_candle_verified": matched,
        "historical_source_authenticated": False,
        "model_ready": False,
    }


# ============================================================
# 19. SYNTHETIC TEST FIXTURE
# ============================================================

def create_test_result(timeframe):

    return {
        "status": "review_required",
        "image_sha256": f"synthetic_{timeframe}",
        "fields": {
            "symbol": "BTCUSD",
            "exchange": "DELTA",
            "timeframe": timeframe,
            "clock": "01:09:35",
            "timezone": "UTC-6",
            "candle_status": "unknown",
        },
        "ohlc": {
            "open": 56971.0,
            "high": 57102.5,
            "low": 56466.5,
            "close": 56675.5,
        },
        "uncertain": [],
        "ohlc_geometry_valid": True,
        "model_ready": False,
    }


def expect_error(function):

    try:

        function()

    except OCRError:

        return True

    return False


# ============================================================
# 20. COMPLETE SELF-TEST
# ============================================================

def run_self_test():

    print("=" * 75)

    print(
        "BTCUSD V3 — HYBRID OCR SELF-TEST"
    )

    print(
        "Module version:",
        MODULE_VERSION,
    )

    print("=" * 75)

    tesseract = check_tesseract()

    print()

    print("--- OCR ENVIRONMENT ---")

    print(
        json.dumps(
            tesseract,
            indent=2,
        )
    )

    checks = {}

    checks["Tesseract executable available"] = (
        tesseract["available"]
    )

    # Header parser test.
    header = (
        "BTCUSD · 15m · Delta "
        "O56,971.0 H57,102.5 "
        "L56,466.5 C56,675.5"
    )

    fields, quality = parse_header(
        [header, header]
    )

    checks["BTCUSD symbol recognized"] = (
        fields["symbol"] == "BTCUSD"
    )

    checks["Delta exchange recognized"] = (
        fields["exchange"] == "DELTA"
    )

    checks["15M timeframe recognized"] = (
        fields["timeframe"] == "15M"
    )

    for timeframe in ("1H", "4H"):

        text = header.replace(
            "15m",
            timeframe.lower(),
        )

        parsed, _ = parse_header(
            [text, text]
        )

        checks[
            f"{timeframe} timeframe recognized"
        ] = (
            parsed["timeframe"] == timeframe
        )

    expected_ohlc = {
        "open": 56971.0,
        "high": 57102.5,
        "low": 56466.5,
        "close": 56675.5,
    }

    for field in FIELDS:

        checks[
            f"{field.upper()} extraction"
        ] = (
            fields[field]
            == expected_ohlc[field]
        )

    checks["Dual OCR agreement"] = all(
        quality[field] == "agreement"
        for field in FIELDS
    )

    checks["Conflicting OCR rejected"] = (
        consensus([100, 101])
        == (None, "conflicting")
    )

    checks["Single OCR reading identified"] = (
        consensus([100, None])
        == (100, "single_read")
    )

    checks["Missing OCR identified"] = (
        consensus([None, None])
        == (None, "missing")
    )

    checks["Valid OHLC geometry"] = (
        validate_ohlc(expected_ohlc)
    )

    invalid_ohlc = dict(expected_ohlc)

    invalid_ohlc["high"] = 55000

    checks["Invalid OHLC rejected"] = (
        not validate_ohlc(invalid_ohlc)
    )

    checks["Volume K conversion"] = np.isclose(
        parse_volume("474.83K"),
        474830.0,
    )

    checks["Volume M conversion"] = np.isclose(
        parse_volume("7.02M"),
        7020000.0,
    )

    checks["Invalid volume rejected"] = (
        parse_volume("invalid") is None
    )

    checks["Clock validation"] = (
        parse_clock("01:09:35")
        is not None
    )

    checks["Invalid clock rejected"] = (
        parse_clock("29:99:99")
        is None
    )

    checks["UTC-6 timezone recognized"] = (
        parse_timezone("UTC-6")
        .utcoffset(None)
        .total_seconds()
        == -21600
    )

    checks["UTC+5:30 timezone recognized"] = (
        parse_timezone("UTC+5:30")
        .utcoffset(None)
        .total_seconds()
        == 19800
    )

    checks["Countdown conversion"] = (
        countdown_seconds("05:24")
        == 324
    )

    checks["15M countdown validation"] = (
        validate_countdown("05:24", "15M")
    )

    checks["Invalid countdown rejected"] = (
        not validate_countdown("50:47", "15M")
    )

    # Batch order and identity.
    results = [
        create_test_result("4H"),
        create_test_result("15M"),
        create_test_result("1H"),
    ]

    batch = validate_batch_results(
        results
    )

    checks["Unordered screenshot batch accepted"] = (
        batch["timeframes_complete"]
    )

    checks["Complete OHLC batch"] = (
        batch["extraction_complete"]
    )

    duplicate_batch = validate_batch_results([
        create_test_result("15M"),
        create_test_result("15M"),
        create_test_result("4H"),
    ])

    checks["Duplicate timeframe rejected"] = (
        not duplicate_batch[
            "timeframes_complete"
        ]
    )

    checks["Missing timeframe detected"] = (
        "1H" in duplicate_batch[
            "missing_timeframes"
        ]
    )

    # Timestamp resolution.
    resolved = resolve_batch_capture(
        batch,
        "2026-12-03",
    )

    checks["UTC timestamp conversion"] = (
        resolved["capture_times_utc"]["15M"]
        == "2026-12-03T07:09:35+00:00"
    )

    checks["Shared decision timestamp"] = (
        resolved["decision_time"]
        == "2026-12-03T07:00:00+00:00"
    )

    checks["Capture spread validated"] = (
        resolved["capture_spread_valid"]
    )

    checks["Completed 15M boundary"] = (
        resolved["boundaries"]["15M"][
            "last_completed_open"
        ]
        == "2026-12-03T06:45:00+00:00"
    )

    checks["Completed 1H boundary"] = (
        resolved["boundaries"]["1H"][
            "last_completed_open"
        ]
        == "2026-12-03T06:00:00+00:00"
    )

    checks["Completed 4H boundary"] = (
        resolved["boundaries"]["4H"][
            "last_completed_open"
        ]
        == "2026-12-03T00:00:00+00:00"
    )

    # Historical candle comparison.
    screenshot = create_test_result(
        "15M"
    )

    historical = {
        "time": "2026-12-03T06:45:00+00:00",
        **expected_ohlc,
    }

    comparison = compare_completed_candle(
        screenshot,
        historical,
        confirmed_candle_open=historical["time"],
        capture_timestamp=(
            "2026-12-03T07:09:35+00:00"
        ),
        candle_identity_confirmed=True,
        traded_price_confirmed=True,
    )

    checks["Historical OHLC matched"] = (
        comparison["ohlc_matched"]
    )

    forming = create_test_result("15M")

    forming["fields"]["candle_status"] = (
        "forming_indicated"
    )

    checks["Forming candle rejected"] = (
        expect_error(
            lambda: compare_completed_candle(
                forming,
                historical,
                historical["time"],
                "2026-12-03T07:09:35+00:00",
                True,
                True,
            )
        )
    )

    checks["Unconfirmed candle rejected"] = (
        expect_error(
            lambda: compare_completed_candle(
                screenshot,
                historical,
                historical["time"],
                "2026-12-03T07:09:35+00:00",
            )
        )
    )

    mismatched = dict(historical)

    mismatched["close"] = 56700.0

    mismatch_result = compare_completed_candle(
        screenshot,
        mismatched,
        historical["time"],
        "2026-12-03T07:09:35+00:00",
        True,
        True,
    )

    checks["Historical mismatch detected"] = (
        not mismatch_result["ohlc_matched"]
    )

    checks["Invalid image handled safely"] = (
        extract_fields(
            b"invalid-image"
        )["status"] == "invalid_image"
    )

    checks["Screenshot-only inference blocked"] = (
        not batch["model_ready"]
        and not comparison["model_ready"]
        and not resolved["model_ready"]
    )

    # Final report.
    print()

    print("--- VALIDATION CHECKS ---")

    for name, passed in checks.items():

        status = (
            "PASS"
            if passed
            else "FAIL"
        )

        print(
            f"[{status}] {name}"
        )

    passed_count = sum(
        bool(value)
        for value in checks.values()
    )

    print()

    print("-" * 75)

    print(
        f"Validation checks: "
        f"{passed_count}/{len(checks)}"
    )

    print("Required timeframes: 15M, 1H, 4H")

    print("Restricted OCR regions: CONFIGURED")

    print("OHLC parser: TESTED")

    print("Volume parser: TESTED")

    print("Timestamp resolution: TESTED")

    print("Historical comparison: TESTED")

    print("Real screenshot OCR accuracy: PENDING")

    print("Historical API authentication: PENDING")

    print("Screenshot-only inference: BLOCKED")

    print("Original models modified: NO")

    print("Original strategies modified: NO")

    print("Automatic trading: NO")

    if not all(checks.values()):

        raise OCRError(
            "HYBRID OCR SELF-TEST FAILED."
        )

    print()

    print(
        "HYBRID OCR SELF-TEST: PASSED"
    )

    print("=" * 75)

    return checks


# ============================================================
# 21. REPORT DISPLAY
# ============================================================

def print_batch_report(batch):

    rows = []

    for result in batch.get(
        "results",
        [],
    ):

        fields = result.get(
            "fields",
            {},
        )

        rows.append({
            "Timeframe": fields.get("timeframe"),
            "Symbol": fields.get("symbol"),
            "Open": fields.get("open"),
            "High": fields.get("high"),
            "Low": fields.get("low"),
            "Close": fields.get("close"),
            "Volume": fields.get("volume_display"),
            "Clock": fields.get("clock"),
            "Timezone": fields.get("timezone"),
            "Countdown": fields.get("countdown"),
            "Candle_Status": fields.get(
                "candle_status"
            ),
            "Crosshair": fields.get(
                "crosshair_status"
            ),
        })

    print()

    print("--- SCREENSHOT EXTRACTION ---")

    if rows:

        print(
            pd.DataFrame(rows).to_string(
                index=False
            )
        )

    print()

    print("--- SCREENSHOT ISSUES ---")

    for index, result in enumerate(
        batch.get("results", [])
    ):

        timeframe = result.get(
            "fields",
            {},
        ).get(
            "timeframe",
            "UNKNOWN",
        )

        print()

        print(
            f"Image {index + 1}: {timeframe}"
        )

        for issue in result.get(
            "issues",
            [],
        ):

            print("-", issue)

    print()

    print("--- BATCH STATUS ---")

    print(
        "Timeframes complete:",
        batch["timeframes_complete"],
    )

    print(
        "Extraction complete:",
        batch["extraction_complete"],
    )

    for issue in batch["issues"]:

        print("-", issue)

    print(
        "Model ready:",
        batch["model_ready"],
    )


# ============================================================
# 22. DIRECT EXECUTION
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "BTCUSD V3 hybrid screenshot OCR"
        )
    )

    parser.add_argument(
        "images",
        nargs="*",
        help="Three desktop chart screenshots",
    )

    parser.add_argument(
        "--self-test",
        action="store_true",
    )

    parser.add_argument(
        "--capture-date",
        default=None,
        help=(
            "Independently confirmed chart-local "
            "capture date in YYYY-MM-DD format"
        ),
    )

    parser.add_argument(
        "--output",
        default="ocr_report.json",
    )

    args = parser.parse_args()

    if args.self_test or not args.images:

        run_self_test()

    else:

        batch = verify_batch(
            args.images
        )

        print_batch_report(
            batch
        )

        if (
            args.capture_date
            and batch["timeframes_complete"]
        ):

            try:

                batch["capture_resolution"] = (
                    resolve_batch_capture(
                        batch,
                        args.capture_date,
                    )
                )

            except OCRError as exc:

                batch["capture_resolution_error"] = (
                    str(exc)
                )

        Path(args.output).write_text(
            json.dumps(
                batch,
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        print()

        print(
            "OCR report saved:",
            args.output,
        )
