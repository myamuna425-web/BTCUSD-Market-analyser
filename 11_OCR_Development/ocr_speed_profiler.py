
# STEP 9I.5C.4H.1 — OCR PERFORMANCE PROFILING

import cProfile
import pstats
import time
from pathlib import Path

import pytesseract
import hybrid_ocr_final as ocr

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

ROOT = Path.home() / "OneDrive/Pictures/Screenshots"

IMAGES = {
    "15M": ROOT / "Screenshot 2026-12-06 135540.png",
    "1H": ROOT / "Screenshot 2026-12-06 135508.png",
    "4H": ROOT / "Screenshot 2026-12-06 135609.png"
}

FIELDS = ["open", "high", "low", "close"]

REPORT = Path("OCR_Speed_Profile.txt")

with REPORT.open("w", encoding="utf-8") as report:

    for tf, path in IMAGES.items():

        if not path.is_file():
            raise FileNotFoundError(path)

        for recovery in [False, True]:

            mode = "FULL" if recovery else "BASELINE"

            print(
                f"\nProcessing {tf} — {mode}",
                flush=True
            )

            profiler = cProfile.Profile()
            start = time.perf_counter()

            profiler.enable()

            try:
                result = ocr.extract_fields(
                    path.read_bytes(),
                    use_recovery=recovery
                )
            finally:
                profiler.disable()

            elapsed = time.perf_counter() - start

            fields = result.get("fields", {})

            summary = (
                f"\n{'=' * 70}\n"
                f"TIMEFRAME: {tf}\n"
                f"MODE: {mode}\n"
                f"ELAPSED: {elapsed:.2f}s\n"
                f"OHLC: "
                f"{ {k: fields.get(k) for k in FIELDS} }\n"
                f"QUALITY: {result.get('quality')}\n"
            )

            print(summary, flush=True)
            report.write(summary)

            stats = pstats.Stats(
                profiler, stream=report
            )

            stats.strip_dirs()
            stats.sort_stats("cumulative")
            stats.print_stats(40)

            report.flush()

print(f"\nProfile saved: {REPORT.resolve()}")
