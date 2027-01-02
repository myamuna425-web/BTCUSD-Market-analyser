
"""Mobile OCR candidate. Extraction only; no market authorization."""

import re
import json
import argparse
import hashlib
import shutil

from pathlib import Path
from PIL import Image, ImageOps

import numpy as np
import cv2
import pytesseract


# ============================================================
# 1. TESSERACT CONFIGURATION
# ============================================================

tesseract_path = Path(
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

if not shutil.which("tesseract") and tesseract_path.is_file():
    pytesseract.pytesseract.tesseract_cmd = str(tesseract_path)


OCR_BUILD = "V10-mobile-linux-2027-01-02-r4-candidate"

NUM = r'(?:\d{1,3}(?:,\d{3})+|\d+)\.\d'

TIMEFRAME_LIMITS = {
    "15M": 900,
    "1H": 3600,
    "4H": 14400
}


# ============================================================
# 2. VALIDATION HELPERS
# ============================================================

def price(s):

    if not re.fullmatch(NUM, s):
        return None

    v = float(s.replace(",", ""))

    return v if v > 0 and v * 2 == round(v * 2) else None


def clean_axis_price_text(text):
    """Strip OCR box borders and whitespace after thousands separators.

    Do not infer digits or decimal separators; price() still verifies syntax
    and the 0.5 tick grid. Keep raw OCR text in diagnostics.
    """
    text = text.strip(" \t\r\n|[]:")
    return re.sub(r"(?<=\d),[ \t]+(?=\d{3}(?:,|\.|$))", ",", text)


def clean_axis_timer_text(text):
    """Strip only outside box-border marks, never alter timer digits."""
    return text.strip(" \t\r\n|[]")


def unique(values):

    s = {x for x in values if x is not None}

    return next(iter(s)) if len(s) == 1 else None


def valid_timer(t, timeframe):

    if not t:
        return False

    if not re.fullmatch(
        r'(?:\d{1,2}:)?[0-5]\d:[0-5]\d', t
    ):
        return False

    seconds = 0

    for part in t.split(":"):
        seconds = seconds * 60 + int(part)

    return 0 <= seconds <= TIMEFRAME_LIMITS.get(
        timeframe, -1
    )


# ============================================================
# 3. STANDARD OCR
# ============================================================

def read(im, psm=7):

    g = ImageOps.autocontrast(im.convert("L"))

    a = np.asarray(g)

    if np.median(a) < 128:
        g = ImageOps.invert(g)

    scale = max(
        2,
        min(5, round(1800 / g.width))
    )

    g = g.resize((
        g.width * scale,
        g.height * scale
    ))

    g = ImageOps.expand(
        g,
        border=12,
        fill=255
    )

    return pytesseract.image_to_string(
        g,
        config=f"--psm {psm}",
        timeout=12
    ).strip()


def targeted_read(im, channel, binary=False, psm=7, whitelist=None):
    a = np.asarray(im.convert("RGB"))
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) if channel == "gray" else a.min(2)
    g = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX)
    if np.median(g) < 128:
        g = 255-g
    g = cv2.resize(g, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
    if binary:
        g = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    g = cv2.copyMakeBorder(g, 25, 25, 25, 25, cv2.BORDER_CONSTANT, value=255)
    config = f"--psm {psm}"
    if whitelist:
        config += f" -c tessedit_char_whitelist={whitelist}"
    return pytesseract.image_to_string(g, config=config, timeout=12).strip()


def strict_consensus(readings):
    """Both preprocessing channels must support the same value; no valid conflict."""
    groups = [{v for ch, _, v in readings if ch == c and v is not None}
              for c in ("gray", "min")]
    return next(iter(groups[0])) if len(groups[0]) == 1 and groups[0] == groups[1] else None


def clock_consistent_timer(timer, timeframe, clock_pairs):
    if not valid_timer(timer, timeframe) or len(set(clock_pairs)) != 1:
        return False
    clock, zone = clock_pairs[0]
    th,tm,ts = map(int, clock.split(":"))
    z = re.fullmatch(r"UTC([+-])(\d{1,2})(?::([0-5]\d))?",zone)
    if not z:
        return False
    offset = (int(z[2])*60+int(z[3] or 0))*60*(1 if z[1]=="+" else -1)
    if abs(offset)>14*3600:
        return False
    period=TIMEFRAME_LIMITS[timeframe]
    expected=period-(th*3600+tm*60+ts-offset)%period
    remaining=0
    for part in timer.split(":"):
        remaining=remaining*60+int(part)
    return abs(remaining-expected)<=2


def tight_badge_read(im, x, y, bw, bh, timeframe, timer=False):
    # Re-read the observed label only, never generate a value from header or clock.
    margin = round(bw * (.09 if timer else .04))
    crop = im.crop((x+margin, y+round(bh*(.52 if timer else .04)),
                    x+bw-margin, y+bh-2 if timer else y+round(bh*.49)))
    readings = []
    for channel in ("gray", "min"):
        for binary in (False, True):
            token = targeted_read(crop, channel, binary,
                                  whitelist="0123456789:" if timer else "0123456789,.")
            if timer:
                value = clean_axis_timer_text(token)
                value = value if valid_timer(value, timeframe) else None
            else:
                value = price(clean_axis_price_text(token))
            readings.append((channel, token, value))
    return strict_consensus(readings), readings


# ============================================================
# 4. PRICE RECOVERY
# ============================================================

def recover_price(im):

    g = ImageOps.autocontrast(im.convert("L"))

    if np.median(np.asarray(g)) < 128:
        g = ImageOps.invert(g)

    g = g.resize(
        (g.width * 6, g.height * 6),
        Image.Resampling.LANCZOS
    )

    g = ImageOps.expand(
        g,
        border=24,
        fill=255
    )

    raw = pytesseract.image_to_string(
        g,
        config=(
            "--psm 7 "
            "-c tessedit_char_whitelist=0123456789,."
        ),
        timeout=12
    ).strip()

    return raw, price(clean_axis_price_text(raw))


def recover_conflicting_price(im):
    """Read the axis label again without using header prices as OCR input.

    Two preprocessing families must independently support the same valid
    price, with no conflicting valid re-read. The caller still requires
    an independently extracted header close and the original validator.
    """
    readings = []
    for inset in (0, max(1, round(im.width * .025))):
        candidate = im.crop((inset, 0, im.width - inset, im.height))
        token, value = recover_price(candidate)
        readings.append(("grayscale", token, value))
        g = ImageOps.autocontrast(candidate.convert("L"))
        if np.median(np.asarray(g)) < 128:
            g = ImageOps.invert(g)
        g = g.resize((g.width * 6, g.height * 6), Image.Resampling.LANCZOS)
        g = ImageOps.expand(g, border=24, fill=255)
        g = g.point(lambda p: 255 if p > 128 else 0)
        token = pytesseract.image_to_string(
            g,
            config="--psm 7 -c tessedit_char_whitelist=0123456789,.",
            timeout=12
        ).strip()
        readings.append(("threshold", token, price(clean_axis_price_text(token))))
    by_method = {
        method: {v for m, _, v in readings if m == method and v is not None}
        for method in ("grayscale", "threshold")
    }
    values = by_method["grayscale"] | by_method["threshold"]
    resolved = (
        next(iter(values)) if len(values) == 1 and
        by_method["grayscale"] == by_method["threshold"] else None
    )
    return resolved, readings


def recover_tight_axis_price(im):
    """Read the colored price label after removing edge interference.
    No header value or expected answer is supplied to this function.
    Require matching strict numeric OCR across gray and Otsu variants,
    and reject competing valid values instead of selecting by header.
    """
    readings = []
    for margin in (.04, .06):
        inset = max(1, round(im.width * margin))
        top = max(1, round(im.height * .08))
        bottom = max(1, round(im.height * .15))
        if im.width <= 2*inset or im.height <= top+bottom:
            continue
        for method in ("tight_gray", "tight_otsu"):
            end = im.height - (bottom if method == "tight_otsu" else 0)
            a = np.asarray(im.crop((inset, top, im.width-inset, end)).convert("RGB"))
            a = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
            a = cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX)
            if np.median(a) < 128:
                a = 255-a
            a = cv2.resize(a, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
            if method == "tight_otsu":
                a = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
            a = cv2.copyMakeBorder(a, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
            token = pytesseract.image_to_string(
                a, config="--psm 7 -c tessedit_char_whitelist=0123456789,.",
                timeout=12).strip()
            readings.append((method, token, price(clean_axis_price_text(token))))
    by_method = {method: {v for m, _, v in readings if m == method and v is not None}
                 for method in ("tight_gray", "tight_otsu")}
    values = by_method["tight_gray"] | by_method["tight_otsu"]
    if len(values) == 1 and by_method["tight_gray"] == by_method["tight_otsu"]:
        return next(iter(values)), readings
    return None, readings


def recover_decimal(tokens, closing_price):

    if closing_price is None:
        return None

    recovered_values = []

    for raw_token in tokens:

        if not raw_token:
            continue

        token = raw_token.strip(" |:")

        if not re.fullmatch(
            r'[0-9][0-9,.]{3,}', token
        ):
            continue

        digits = re.sub(r'[,.]', '', token)

        if len(digits) < 2:
            continue

        recovered = price(
            digits[:-1] + "." + digits[-1]
        )

        if recovered == closing_price:
            recovered_values.append(recovered)

    return unique(recovered_values)


# ============================================================
# 5. COUNTDOWN RECOVERY
# ============================================================

def recover_countdown(im, x, y, bw, bh, timeframe):

    timer_crop = im.crop((
        x,
        y + bh // 2 - max(1, round(bh * 0.08)),
        x + bw,
        y + bh
    ))

    g = ImageOps.autocontrast(
        timer_crop.convert("L")
    )

    if np.median(np.asarray(g)) < 128:
        g = ImageOps.invert(g)

    g = g.resize(
        (g.width * 8, g.height * 8),
        Image.Resampling.LANCZOS
    )

    g = ImageOps.expand(
        g,
        border=24,
        fill=255
    )

    threshold = g.point(
        lambda p: 255 if p > 128 else 0
    )

    recovered_timers = []
    raw_timers = []

    for variant in (g, threshold):

        for psm in (7, 8):

            candidate = pytesseract.image_to_string(
                variant,
                config=(
                    f"--psm {psm} "
                    "-c tessedit_char_whitelist=0123456789:"
                ),
                timeout=12
            ).strip()

            raw_timers.append(candidate)

            cleaned = clean_axis_timer_text(candidate)
            if valid_timer(cleaned, timeframe):
                recovered_timers.append(cleaned)

    return unique(recovered_timers), raw_timers


# ============================================================
# 6. AXIS LABEL SELECTION
# ============================================================

def select_axis(candidates, timeframe):

    valid = [
        c for c in candidates
        if c["price"] is not None
        and valid_timer(c["countdown"], timeframe)
    ]

    if valid:

        return (
            unique([c["price"] for c in valid]),
            unique([c["countdown"] for c in valid])
        )

    possible = [
        c for c in candidates
        if c["price"] is not None
        or (
            valid_timer(c["countdown"], timeframe)
            and re.fullmatch(
                r'[0-9][0-9,.]{3,}',
                clean_axis_price_text(c["price_raw"])
            )
        )
    ]

    if len(possible) == 1:

        c = possible[0]

        return (
            c["price"],
            c["countdown"]
            if valid_timer(c["countdown"], timeframe)
            else None
        )

    return None, None


# ============================================================
# 7. IMAGE PREPARATION
# ============================================================

def prepare_image(im):
    """Preserve the original small-image route; also crop verified bright padding
    on larger copies of the same portrait chart before using relative ROIs."""
    w, h = im.size
    rgb = np.asarray(im)
    mask = rgb.min(2) < 230
    xs = np.flatnonzero(mask.mean(0) > 0.5)
    ys = np.flatnonzero(mask.mean(1) > 0.5)
    if len(xs) and len(ys):
        x, y, X, Y = int(xs[0]), int(ys[0]), int(xs[-1])+1, int(ys[-1])+1
        if X-x >= .8*w and Y-y >= .8*h:
            if w < 320:
                im = im.crop((x,y,X,Y))
            else:
                # Only remove external nearly-white padding, not chart elements.
                edges = [rgb[:, :x], rgb[:, X:], rgb[:y, :], rgb[Y:, :]]
                bright = all(not e.size or float((e.min(2) >= 225).mean()) >= .95 for e in edges)
                if bright and (x or y or X!=w or Y!=h):
                    im = im.crop((x,y,X,Y))
    if w < 320:
        im = im.resize((im.width*2, im.height*2), Image.Resampling.LANCZOS)
    return im


# ============================================================
# 8. MAIN MOBILE OCR EXTRACTION
# ============================================================

def extract(path):

    path = Path(path)

    with Image.open(path) as source:
        im = ImageOps.exif_transpose(source).convert("RGB")

    w, h = im.size

    if not (
        w >= 240
        and h > w
        and w * h < 25000000
    ):
        raise ValueError("Unsupported portrait image")

    low_res = w < 320

    im = prepare_image(im)

    w, h = im.size

    def crop(x, y, X, Y):

        return im.crop((
            round(x * w),
            round(y * h),
            round(X * w),
            round(Y * h)
        ))

    # --------------------------------------------------------
    # 8.1 Header and footer extraction
    # --------------------------------------------------------

    raw = {
        "top": read(
            crop(.015, .05, .83, .24), 6
        ),
        "bottom": read(
            crop(.02, .94, .98, 1), 6
        )
    }

    top = raw["top"]

    matches = list(re.finditer(
        r'\b([A-Z][A-Z0-9]{2,15})'
        r'\s*[·.\-:]\s*(15m?|1h|4h)'
        r'\s*[·.\-:]\s*([A-Za-z]+)',
        top,
        re.I
    ))

    def tf(s):

        return (
            "15M"
            if s.lower() in ("15", "15m")
            else s.upper()
        )

    symbol = unique([
        m[1].upper() for m in matches
    ])

    exchange = unique([
        m[3].upper() for m in matches
    ])

    timeframe = unique([
        tf(m[2]) for m in matches
    ])

    # --------------------------------------------------------
    # 8.2 OHLC extraction
    # --------------------------------------------------------

    fields = {}

    for k, label in zip(
        ("open", "high", "low", "close"),
        ("[O0]{1,2}", "H", "L", "C")
    ):

        pattern = (
            r'(?<![\w.,])'
            + label
            + r'\s*('
            + NUM
            + r')(?![\d.,])'
        )

        fields[k] = unique([
            price(m[1])
            for m in re.finditer(
                pattern, top, re.I
            )
        ])

    # Read a narrower header only if an original field is missing.
    # The two independent channel outputs must agree; do not overwrite a
    # successful original read or infer a value from the axis.
    if low_res and (None in (symbol, exchange, timeframe) or None in fields.values()):
        reads = [(channel, targeted_read(crop(.08,.085,.83,.18), channel, psm=6))
                 for channel in ("gray", "min")]
        raw["header_recovery"] = reads
        if None in (symbol, exchange, timeframe):
            identities = []
            for channel, token in reads:
                found = list(re.finditer(
                    r'\b([A-Z][A-Z0-9]{2,15})\s*[·.\-:]+\s*(15m?|1h|4h)'
                    r'\s*[·.\-:]+\s*([A-Za-z]+)', token, re.I))
                result = unique([(m[1].upper(), m[3].upper(), tf(m[2])) for m in found])
                identities.append((channel, token, result))
            recovered = strict_consensus(identities)
            if recovered and all(old is None or old == new for old,new in
                                 zip((symbol,exchange,timeframe),recovered)):
                symbol, exchange, timeframe = recovered
        for key, label in zip(("open","high","low","close"), ("[O0]{1,2}","H","L","C")):
            if fields[key] is not None:
                continue
            pattern = r'(?<![\w.,])'+label+r'\s*('+NUM+r')(?![\d.,])'
            parsed = [(channel, token, unique([price(m[1]) for m in
                       re.finditer(pattern,token,re.I)])) for channel,token in reads]
            fields[key] = strict_consensus(parsed)

    # --------------------------------------------------------
    # 8.3 Volume, clock and timezone
    # --------------------------------------------------------

    vol = re.findall(
        r'\bVolume\s+(\d+(?:\.\d+)?)\s*([KMB])\b',
        top,
        re.I
    )

    clock = re.findall(
        r'\b((?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d)'
        r'\s*(UTC[+-]\d{1,2}(?::[0-5]\d)?)\b',
        raw["bottom"]
    )

    # --------------------------------------------------------
    # 8.4 Detect colored axis labels
    # --------------------------------------------------------

    a = np.asarray(im).astype(np.int16)

    r = a[:, :, 0]
    g = a[:, :, 1]
    b = a[:, :, 2]

    mask = (
        ((r - g > 30) & (r - b > 25))
        |
        ((g - r > 20) & (g - b > 8))
    ).astype("uint8")

    mask[:int(.1 * h)] = 0
    mask[int(.95 * h):] = 0
    mask[:, :int(.72 * w)] = 0

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        np.ones((3, 5), np.uint8)
    )

    _, _, stats, _ = cv2.connectedComponentsWithStats(
        mask
    )

    candidates = []

    # --------------------------------------------------------
    # 8.5 Extract axis price and countdown
    # --------------------------------------------------------

    for x, y, bw, bh, area in stats[1:]:

        if (
            bw < .08 * w
            or bh < .018 * h
            or bh > .09 * h
            or area < .45 * bw * bh
        ):
            continue

        price_crop = im.crop((
            x,
            y,
            x + bw,
            y + bh // 2
        ))

        timer_crop = im.crop((
            x,
            y + bh // 2,
            x + bw,
            y + bh
        ))

        p = read(price_crop, 7)
        t = read(timer_crop, 7)

        v = price(clean_axis_price_text(p))

        timer_text = clean_axis_timer_text(t)

        cd = (
            timer_text
            if valid_timer(timer_text, timeframe)
            else None
        )

        recovery_raw = None
        decimal_recovered = False
        timer_recovery_raw = []

        # ----------------------------------------------------
        # 8.6 Original low-resolution timer recovery
        # ----------------------------------------------------

        if (
            low_res
            and cd is None
            and re.fullmatch(
                r'[0-9][0-9,.]{3,}',
                clean_axis_price_text(p)
            )
        ):

            timer_crop = im.crop((
                x,
                y + bh // 2 - max(
                    1, round(bh * .055)
                ),
                x + bw,
                y + bh
            ))

            tg = ImageOps.autocontrast(
                timer_crop.convert("L")
            )

            if np.median(np.asarray(tg)) < 128:
                tg = ImageOps.invert(tg)

            tg = tg.resize((
                tg.width * 6,
                tg.height * 6
            ))

            tg = ImageOps.expand(
                tg,
                border=24,
                fill=255
            )

            t2 = pytesseract.image_to_string(
                tg,
                config=(
                    "--psm 7 "
                    "-c tessedit_char_whitelist=0123456789:"
                ),
                timeout=12
            ).strip()

            timer_recovery_raw.append(t2)

            t2_clean = clean_axis_timer_text(t2)
            if valid_timer(t2_clean, timeframe):
                cd = t2_clean

        # ----------------------------------------------------
        # 8.7 Independent price OCR recovery
        # ----------------------------------------------------

        if (
            v is None
            and cd is not None
            and re.fullmatch(
                r'[0-9][0-9,.]{3,}',
                clean_axis_price_text(p)
            )
        ):

            recovery_raw, recovered = recover_price(
                price_crop
            )

            if (
                recovered is not None
                and recovered == fields.get("close")
            ):
                v = recovered

        # ----------------------------------------------------
        # 8.8 Correct malformed decimal separators
        # ----------------------------------------------------

        if (
            low_res
            and v is None
            and cd is not None
        ):

            recovered = recover_decimal(
                [p, recovery_raw],
                fields.get("close")
            )

            if recovered is not None:

                v = recovered
                decimal_recovered = True

        # Additional independent read for full-size screenshots: the
        # unfiltered OCR can emit nonnumeric border marks.  Never substitute
        # the header close for unreadable axis digits.  A newly read axis
        # value must independently match the header close.
        if v is None and fields.get("close") is not None and bh >= .025 * h:
            readings = []
            for inset in (0, max(1, round(bw * .025))):
                box = (inset, 0, price_crop.width - inset, price_crop.height)
                token, candidate = recover_price(price_crop.crop(box))
                readings.append(token)
            valid_reads = set(
                price(clean_axis_price_text(token)) for token in readings
            ) - {None}
            if valid_reads == {fields["close"]}:
                v = next(iter(valid_reads))
            recovery_raw = " / ".join(readings)

        # A syntactically valid price can still contain a misread digit.
        # Only retry an identified price/countdown pair; never replace
        # the axis with the header close unless a separate image re-read
        # independently returns that exact price.
        conflict_reads = []
        if (
            v is not None and fields.get("close") is not None
            and v != fields["close"] and valid_timer(cd, timeframe)
        ):
            corrected, conflict_reads = recover_conflicting_price(price_crop)
            if corrected is None or corrected != fields["close"]:
                corrected, tight_reads = recover_tight_axis_price(price_crop)
                conflict_reads.extend(tight_reads)
            if corrected is not None and corrected == fields["close"]:
                v = corrected
            recovery_raw = repr(conflict_reads)

        # ----------------------------------------------------
        # 8.9 Enhanced countdown recovery
        # ----------------------------------------------------

        if (
            cd is None
            and v is not None
            and (low_res or v == fields.get("close"))
        ):

            recovered_cd, extra_raw = recover_countdown(
                im,
                x,
                y,
                bw,
                bh,
                timeframe
            )

            timer_recovery_raw.extend(extra_raw)

            if recovered_cd is not None:
                cd = recovered_cd

        # Independent tight-crop rescue for unreadable colored labels.
        # A price candidate still must match the independently read header.
        tight_reads = []
        if v is None and fields.get("close") is not None and bh >= .025*h:
            candidate, tight_reads = tight_badge_read(im,x,y,bw,bh,timeframe)
            if candidate == fields["close"]:
                v = candidate
        if (cd is None or not clock_consistent_timer(cd, timeframe, clock)) and v is not None and v == fields.get("close"):
            candidate, timer_reads = tight_badge_read(im,x,y,bw,bh,timeframe,timer=True)
            timer_recovery_raw.extend(timer_reads)
            if candidate is not None and clock_consistent_timer(candidate,timeframe,clock):
                cd = candidate
        conflict_reads.extend(tight_reads)

        # ----------------------------------------------------
        # 8.10 Store candidate diagnostics
        # ----------------------------------------------------

        candidates.append({
            "decimal_recovered": decimal_recovered,
            "recovery_raw": recovery_raw,
            "conflicting_price_reads": conflict_reads,
            "timer_recovery_raw": timer_recovery_raw,
            "box": [
                int(z) for z in (x, y, bw, bh)
            ],
            "price_raw": p,
            "countdown_raw": t,
            "price": v,
            "countdown": cd
        })

    # --------------------------------------------------------
    # 8.11 Final axis selection
    # --------------------------------------------------------

    axis_price, countdown = select_axis(
        candidates,
        timeframe
    )

    # --------------------------------------------------------
    # 8.12 Final output — original interface preserved
    # --------------------------------------------------------

    return dict(
        file=path.name,

        sha256=hashlib.sha256(
            path.read_bytes()
        ).hexdigest(),

        layout="MOBILE",
        ocr_build=OCR_BUILD,

        symbol=symbol,
        exchange=exchange,
        timeframe=timeframe,

        **fields,

        volume_display=unique([
            n + u.upper() for n, u in vol
        ]),

        clock=unique([
            c for c, z in clock
        ]),

        timezone=unique([
            z for c, z in clock
        ]),

        axis_price=axis_price,
        countdown=countdown,

        raw=raw,
        axis_candidates=candidates,

        price_mode=None,
        capture_timestamp=None,

        production_ready=False,
        trade_authorized=False
    )


# ============================================================
# 9. COMMAND-LINE EXECUTION
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "images",
        nargs="+"
    )

    parser.add_argument(
        "--output",
        default="Mobile_Generalized_V3.json"
    )

    args = parser.parse_args()

    results = [
        extract(x) for x in args.images
    ]

    Path(args.output).write_text(
        json.dumps(results, indent=2),
        encoding="utf-8"
    )

    print(
        json.dumps(results, indent=2)
    )
