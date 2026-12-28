
import io
import math
import re

import pandas as pd
import pytesseract
from PIL import Image, ImageEnhance, ImageOps


FIELDS = ("open", "high", "low", "close")

MONTHS = {
    "jan": 1, "feb": 2, "mar": 3,
    "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9,
    "oct": 10, "nov": 11, "dec": 12
}

PRICE = r"\d{1,3}(?:,\d{3})*(?:\.\d+)?"

OHLC_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])"
    r"[O0]\s*(" + PRICE + r")"
    r"\s*H\s*(" + PRICE + r")"
    r"\s*L\s*(" + PRICE + r")"
    r"\s*C\s*(" + PRICE + r")",
    re.IGNORECASE
)

DATE_PATTERN = re.compile(
    r"(?<!\d)"
    r"(\d{1,2})\s*"
    r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
    r"\s*['’]?\s*(\d{2,4})"
    r"\s+(\d{1,2}):(\d{2})"
    r"(?!\d)",
    re.IGNORECASE
)

ZONE_PATTERN = re.compile(
    r"\bUTC\s*([+-])\s*(\d{1,2})"
    r"(?::(\d{2}))?\b",
    re.IGNORECASE
)

SYMBOL_PATTERN = re.compile(
    r"\bBTCUSD\b",
    re.IGNORECASE
)

TIMEFRAME_PATTERN = re.compile(
    r"\b4h\b",
    re.IGNORECASE
)


def _ocr(image, psm):
    try:
        return pytesseract.image_to_string(
            image,
            lang="eng",
            config=f"--oem 3 --psm {psm}",
            timeout=15
        ).strip()
    except Exception:
        return ""


def _variants(crop, scale=4):
    large = crop.resize(
        (crop.width * scale, crop.height * scale),
        Image.Resampling.LANCZOS
    )

    gray = ImageOps.grayscale(large)

    enhanced = ImageEnhance.Contrast(
        ImageEnhance.Sharpness(gray).enhance(1.8)
    ).enhance(2.5)

    return {
        "original": large,
        "contrast": enhanced,
        "inverted": ImageOps.invert(enhanced)
    }


def _consensus(values):
    if len(values) < 2:
        return None

    unique = set(values)

    if len(unique) != 1:
        return None

    return values[0]


def _parse_ohlc(text):
    normalized = re.sub(r"\s+", " ", text)

    matches = list(
        OHLC_PATTERN.finditer(normalized)
    )

    if len(matches) != 1:
        return None

    try:
        numbers = [
            float(token.replace(",", ""))
            for token in matches[0].groups()
        ]
    except ValueError:
        return None

    o, h, l, c = numbers

    if not all(
        math.isfinite(value) and value > 0
        for value in numbers
    ):
        return None

    if not (
        l <= min(o, c) <= max(o, c) <= h
    ):
        return None

    return tuple(numbers)


def _parse_date(text):
    normalized = re.sub(
        r"\s+",
        " ",
        text.replace("’", "'")
    )

    matches = list(
        DATE_PATTERN.finditer(normalized)
    )

    if len(matches) != 1:
        return None

    day, month, year, hour, minute = (
        matches[0].groups()
    )

    year = int(year)

    if year < 100:
        year += 2000

    try:
        return pd.Timestamp(
            year=year,
            month=MONTHS[month.lower()],
            day=int(day),
            hour=int(hour),
            minute=int(minute)
        ).isoformat()
    except (ValueError, TypeError):
        return None


def _parse_offset(text):
    matches = list(
        ZONE_PATTERN.finditer(text)
    )

    if len(matches) != 1:
        return None

    sign, hours, minutes = matches[0].groups()

    hours = int(hours)
    minutes = int(minutes or 0)

    if minutes >= 60:
        return None

    total = hours * 60 + minutes

    if total > 14 * 60:
        return None

    return -total if sign == "-" else total


def extract_screenshot(
    image_bytes,
    tesseract_executable=None
):
    result = {
        "status": "INSUFFICIENT_DATA",
        "reason": None,
        "symbol": None,
        "timeframe": None,
        "ohlc": None,
        "crosshair_utc": None,
        "ocr_consensus": False,
        "timestamp_consensus": False,
        "timezone_consensus": False,
        "signal_authorized": False,
        "live_order_permission": False
    }

    if not isinstance(image_bytes, bytes):
        result["reason"] = "Expected screenshot bytes."
        return result

    if not image_bytes or len(image_bytes) > 25_000_000:
        result["reason"] = "Invalid screenshot size."
        return result

    if tesseract_executable is not None:
        pytesseract.pytesseract.tesseract_cmd = (
            str(tesseract_executable)
        )

    try:
        with Image.open(io.BytesIO(image_bytes)) as opened:
            if opened.format not in (
                "PNG", "JPEG", "WEBP"
            ):
                result["reason"] = (
                    "Unsupported screenshot format."
                )
                return result

            width, height = opened.size

            if (
                width < 1000
                or height < 600
                or width * height > 20_000_000
            ):
                result["reason"] = (
                    "Unsupported screenshot dimensions."
                )
                return result

            image = opened.convert("RGB")

    except Exception:
        result["reason"] = "Cannot decode screenshot."
        return result

    # Layout-specific regions.
    # This module supports the tested Delta chart layout,
    # not arbitrary chart interfaces.

    header = image.crop((
        int(width * 0.035),
        int(height * 0.052),
        int(width * 0.47),
        int(height * 0.095)
    ))

    date_label = image.crop((
        int(width * 0.39),
        int(height * 0.937),
        int(width * 0.52),
        int(height * 0.971)
    ))

    timezone_label = image.crop((
        int(width * 0.85),
        int(height * 0.965),
        width,
        height
    ))

    header_texts = [
        _ocr(picture, psm)
        for picture in _variants(header).values()
        for psm in (6, 7)
    ]

    date_texts = [
        _ocr(picture, psm)
        for picture in _variants(date_label, 6).values()
        for psm in (6, 7)
    ]

    zone_texts = [
        _ocr(picture, psm)
        for picture in _variants(timezone_label).values()
        for psm in (6, 7)
    ]

    # Require multiple consistent readings for the
    # symbol and timeframe, not merely one occurrence.

    symbol_count = sum(
        bool(SYMBOL_PATTERN.search(text))
        for text in header_texts
    )

    timeframe_count = sum(
        bool(TIMEFRAME_PATTERN.search(text))
        for text in header_texts
    )

    if symbol_count < 2 or timeframe_count < 2:
        result["reason"] = (
            "Symbol or timeframe OCR not confirmed."
        )
        return result

    result["symbol"] = "BTCUSD"
    result["timeframe"] = "4h"

    prices = [
        parsed
        for text in header_texts
        if (parsed := _parse_ohlc(text)) is not None
    ]

    consensus_prices = _consensus(prices)

    if consensus_prices is None:
        result["reason"] = (
            "Missing or conflicting OHLC readings."
        )
        return result

    result["ohlc"] = dict(
        zip(FIELDS, consensus_prices)
    )

    result["ocr_consensus"] = True

    dates = [
        parsed
        for text in date_texts
        if (parsed := _parse_date(text)) is not None
    ]

    consensus_date = _consensus(dates)

    if consensus_date is None:
        result["reason"] = (
            "Missing or conflicting crosshair dates."
        )
        return result

    result["timestamp_consensus"] = True

    offsets = [
        parsed
        for text in zone_texts
        if (parsed := _parse_offset(text)) is not None
    ]

    consensus_offset = _consensus(offsets)

    if consensus_offset is None:
        result["reason"] = (
            "Missing or conflicting chart timezones."
        )
        return result

    result["timezone_consensus"] = True

    chart_time = pd.Timestamp(consensus_date)

    utc_time = (
        chart_time
        - pd.Timedelta(minutes=consensus_offset)
    ).tz_localize("UTC")

    result["crosshair_utc"] = utc_time.isoformat()

    result["status"] = "OCR_EVIDENCE_EXTRACTED"

    result["reason"] = (
        "Screenshot evidence extracted. "
        "Historical and completion validation required."
    )

    return result
