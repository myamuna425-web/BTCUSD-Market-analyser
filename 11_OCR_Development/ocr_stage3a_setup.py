# ============================================================
# STAGE 3A — PADDLEOCR ENVIRONMENT VERIFICATION
# ============================================================

import sys
import time
import importlib.metadata as metadata

print("=" * 70)
print("STAGE 3A — PADDLEOCR ENVIRONMENT VERIFICATION")
print("=" * 70)

start = time.perf_counter()

checks = {}

# ============================================================
# 1. ENVIRONMENT
# ============================================================

print("\n--- ENVIRONMENT ---")

print("Python version:", sys.version)
print("Python executable:", sys.executable)

packages = [
    "paddlepaddle",
    "paddleocr",
    "numpy",
    "opencv-python",
    "pillow",
    "pytesseract"
]

for package in packages:

    try:
        version = metadata.version(package)
        print(f"{package:<20}: {version}")
        checks[package] = True

    except metadata.PackageNotFoundError:
        print(f"{package:<20}: NOT INSTALLED")
        checks[package] = False

# ============================================================
# 2. PADDLEPADDLE VERIFICATION
# ============================================================

print("\n--- PADDLEPADDLE TEST ---")

try:

    import paddle

    paddle.set_device("cpu")

    paddle.utils.run_check()

    x = paddle.to_tensor([1.0, 2.0, 3.0])
    result = (x * 2).numpy().tolist()

    checks["paddle_cpu"] = (
        result == [2.0, 4.0, 6.0]
    )

    print("CPU computation:", result)
    print("CPU test:", checks["paddle_cpu"])

except Exception as exc:

    checks["paddle_cpu"] = False
    print("FAILED:", repr(exc))

# ============================================================
# 3. TEXT RECOGNITION MODEL
# ============================================================

print("\n--- PADDLEOCR RECOGNITION MODEL ---")

try:

    from paddleocr import TextRecognition

    model_start = time.perf_counter()

    recognizer = TextRecognition(
        model_name="PP-OCRv5_mobile_rec",
        device="cpu"
    )

    checks["recognition_model"] = True

    print("Model: PP-OCRv5_mobile_rec")
    print("Device: CPU")
    print(
        "Model loading seconds:",
        round(time.perf_counter() - model_start, 2)
    )

except Exception as exc:

    checks["recognition_model"] = False
    print("FAILED:", repr(exc))

# ============================================================
# 4. SYNTHETIC NUMERIC RECOGNITION
# ============================================================

print("\n--- NUMERIC RECOGNITION TEST ---")

test_values = [
    "42,312.5",
    "59,182.5",
    "59,355.5",
    "57,102.5",
    "10:02",
    "03:25:45"
]

correct = 0

if checks.get("recognition_model"):

    import cv2
    import numpy as np

    for expected in test_values:

        image = np.full(
            (80, 400, 3),
            255,
            dtype=np.uint8
        )

        cv2.putText(
            image,
            expected,
            (12, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.4,
            (0, 0, 0),
            2,
            cv2.LINE_AA
        )

        try:

            results = list(
                recognizer.predict(
                    input=image,
                    batch_size=1
                )
            )

            if not results:
                raise RuntimeError("No recognition result")

            result = results[0].json

            data = result.get("res", result)

            actual = str(
                data.get("rec_text", "")
            ).strip()

            confidence = float(
                data.get("rec_score", 0)
            )

            matched = (
                expected.replace(",", "")
                == actual.replace(",", "")
            )

            correct += int(matched)

            print(
                f"Expected: {expected:<12} | "
                f"Actual: {actual:<12} | "
                f"Confidence: {confidence:.4f} | "
                f"{'PASS' if matched else 'FAIL'}"
            )

        except Exception as exc:

            print(
                f"Expected: {expected} | "
                f"FAILED: {repr(exc)}"
            )

checks["numeric_recognition"] = (
    correct == len(test_values)
)

# ============================================================
# 5. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("STAGE 3A — FINAL SUMMARY")
print("=" * 70)

for name, passed in checks.items():

    print(
        f"{name:<25}: "
        f"{'PASS' if passed else 'FAIL'}"
    )

passed_count = sum(checks.values())

print("-" * 70)

print(
    f"Checks passed: "
    f"{passed_count}/{len(checks)}"
)

print(
    f"Synthetic recognition: "
    f"{correct}/{len(test_values)}"
)

print(
    "Environment ready:",
    all(checks.values())
)

print(
    "Processing seconds:",
    round(time.perf_counter() - start, 2)
)

print("Original OCR modified: NO")
print("Original ML/DL modified: NO")
print("Trading strategies modified: NO")
print("Production ready: NO")

print("=" * 70)