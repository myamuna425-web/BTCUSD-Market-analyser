import time
from pathlib import Path
import hybrid_ocr_final as ocr

SCREENSHOT_DIR = Path(
    r"C:\Users\Yamuna M\OneDrive\Pictures\Screenshots"
)

FILES = [
    "Screenshot 2026-12-05 220531.png",
    "Screenshot 2026-12-05 220511.png",
    "Screenshot 2026-12-05 220434.png"
]

FIELDS = [
    "timeframe",
    "open",
    "high",
    "low",
    "close",
    "toolbar_price",
    "axis_price",
    "countdown",
    "clock",
    "timezone"
]

total_start = time.perf_counter()

print("=" * 70)
print("STAGE 5B.1 — PNG FORMAT VALIDATION")
print("=" * 70)

for filename in FILES:

    path = SCREENSHOT_DIR / filename

    print("\nSCREENSHOT:", filename)
    print("-" * 70)

    if not path.exists():
        print("ERROR: File not found")
        continue

    start = time.perf_counter()

    try:

        result = ocr.extract_fields(
            path.read_bytes(),
            use_recovery=True
        )

        fields = result.get("fields", {})

        for field in FIELDS:

            print(
                f"{field:<20}: {fields.get(field)}"
            )

        print("-" * 70)

        print(
            "Processing time:",
            round(time.perf_counter() - start, 2),
            "seconds"
        )

        print(
            "Model ready:",
            result.get("model_ready", False)
        )

    except Exception as exc:

        print("ERROR:", repr(exc))

print("\n" + "=" * 70)

print(
    "Total processing time:",
    round(time.perf_counter() - total_start, 2),
    "seconds"
)

print("=" * 70)