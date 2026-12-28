from pathlib import Path
import joblib
import pandas as pd
import numpy as np

root = Path.cwd() / "BTCUSD_V3_Integration"

names = [
    "V3_TRAIN_Verified_ML_Predictions.joblib",
    "V3_TRAIN_ML_Causal_Feature_Context.joblib"
]

def inspect(obj, name="ROOT"):
    print(f"\n{name}: {type(obj).__name__}")

    if isinstance(obj, pd.DataFrame):
        print("Shape:", obj.shape)
        print("Columns:", list(obj.columns))

        for col in ["Partition", "Model", "Model_Name"]:
            if col in obj.columns:
                print(col, obj[col].value_counts().to_dict())

    elif isinstance(obj, dict):
        for key, value in obj.items():
            inspect(value, str(key))

    elif isinstance(obj, np.ndarray):
        print("Shape:", obj.shape)
        print("Dtype:", obj.dtype)

    elif isinstance(obj, (list, tuple)):
        print("Length:", len(obj))
        if all(isinstance(x, str) for x in obj):
            print("Values:", list(obj))

for name in names:
    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    paths = list(root.rglob(name))

    if len(paths) != 1:
        print("Expected one reference file:", len(paths))
        continue

    try:
        obj = joblib.load(paths[0])
        inspect(obj)
        print("\nINSPECTION: PASS")
    except Exception as exc:
        print("INSPECTION FAILED:", exc)

print("\nNo training performed.")
print("No original artifacts modified.")
