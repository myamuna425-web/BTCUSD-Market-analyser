from pathlib import Path
import joblib
import numpy as np
import pandas as pd

root = Path.cwd()

names = [
    "V3_TRAIN_Entry_Learning_Inputs.joblib",
    "V3_TRAIN_Cover_Learning_Inputs.joblib"
]

def inspect(obj, name="ROOT", depth=0):
    prefix = "  " * depth

    print(
        f"{prefix}{name}: "
        f"{type(obj).__name__}"
    )

    if isinstance(obj, dict):
        for key, value in obj.items():
            inspect(value, str(key), depth + 1)

    elif isinstance(obj, pd.DataFrame):
        print(f"{prefix}Shape: {obj.shape}")
        print(f"{prefix}Columns: {list(obj.columns)}")

    elif isinstance(obj, np.ndarray):
        print(f"{prefix}Shape: {obj.shape}")
        print(f"{prefix}Dtype: {obj.dtype}")

        if np.issubdtype(obj.dtype, np.number):
            print(
                f"{prefix}All finite: "
                f"{np.isfinite(obj).all()}"
            )

    elif isinstance(obj, (list, tuple)):
        print(f"{prefix}Length: {len(obj)}")

        if all(isinstance(x, str) for x in obj):
            print(f"{prefix}Values: {list(obj)}")

    elif isinstance(obj, (str, int, float, bool)):
        print(f"{prefix}Value: {obj}")

for name in names:
    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    matches = list(root.rglob(name))

    if len(matches) != 1:
        print("Expected exactly one file:", len(matches))
        continue

    try:
        data = joblib.load(matches[0])
        inspect(data)
        print("REFERENCE INSPECTION: PASS")

    except Exception as exc:
        print("REFERENCE INSPECTION: FAILED")
        print(type(exc).__name__, str(exc))

print("\nNo training performed.")
print("No original files modified.")
