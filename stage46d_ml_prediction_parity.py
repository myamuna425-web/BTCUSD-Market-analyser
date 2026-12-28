from pathlib import Path
import hashlib
import sys
import joblib
import numpy as np
import pandas as pd

ROOT = Path.cwd()
MODEL_DIR = ROOT / "05_ML_Training_And_Models"

print("=" * 70)
print("STAGE 4.6D.2B4 - FROZEN ML PREDICTION PARITY")
print("=" * 70)

# 1. Locate feature engineering module
paths = list(ROOT.rglob("feature_engineering.py"))

if len(paths) != 1:
    print("Feature module candidates:", paths)
    raise RuntimeError("Expected one feature engineering module.")

sys.path.insert(0, str(paths[0].parent))

from feature_engineering import build_all_features

# 2. Identify original historical data
data_path = ROOT / "01_Raw_Market_Data" / "BTCUSD_15m.csv"

if not data_path.exists():
    raise FileNotFoundError(data_path)

history = pd.read_csv(data_path)
history["time"] = pd.to_datetime(history["time"], utc=True)
history = history.sort_values("time").reset_index(drop=True)

# 3. Frozen model registry
registry = {
    "Frozen25": (
        "Strategy6_OOT_Frozen_Model.joblib",
        "frozen25", 25
    ),
    "Lag140": (
        "Strategy6_Lag140_Candidate_v1.joblib",
        "lag140", 140
    ),
    "LagMomentum146": (
        "Strategy6_LagMomentum146_Candidate_v1.joblib",
        "lagmomentum146", 146
    )
}

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

models = {}
hashes = {}

# 4. Load models without modification
for name, (filename, attr, count) in registry.items():

    path = MODEL_DIR / filename
    hashes[name] = sha256(path)

    obj = joblib.load(path)

    if isinstance(obj, dict):
        candidates = [
            v for v in obj.values()
            if hasattr(v, "predict_proba")
            and hasattr(v, "predict")
        ]

        if len(candidates) != 1:
            print(name, "Artifact keys:", list(obj))
            raise RuntimeError("Ambiguous model structure.")

        model = candidates[0]
    else:
        model = obj

    if not hasattr(model, "predict_proba"):
        raise RuntimeError(f"{name}: probability interface missing.")

    if getattr(model, "n_features_in_", None) != count:
        raise RuntimeError(f"{name}: feature count mismatch.")

    models[name] = model

    print(
        name,
        "| Loaded",
        "| Features:", count,
        "| Classes:", model.classes_
    )

# 5. Fixed historical test timestamps
timestamps = pd.to_datetime([
    "2025-12-10 08:00",
    "2025-12-27 12:00",
    "2026-01-13 20:00",
    "2026-01-31 00:00",
    "2026-02-17 08:00",
    "2026-03-06 16:00",
    "2026-03-23 20:00",
    "2026-04-10 04:00",
    "2026-04-27 12:00",
    "2026-05-14 16:00",
    "2026-06-01 00:00",
    "2026-06-18 08:00"
], utc=True)

results = []

# 6. Compare expanding and bounded histories
for i, timestamp in enumerate(timestamps, 1):

    reference = history.loc[
        history["time"] + pd.Timedelta(minutes=15)
        <= timestamp
    ].copy()

    practical = reference.tail(4096).copy()

    if len(practical) != 4096:
        raise RuntimeError("Insufficient practical history.")

    full = build_all_features(
        reference,
        timestamp,
        include_dl_diagnostics=False
    )

    bounded = build_all_features(
        practical,
        timestamp,
        include_dl_diagnostics=False
    )

    for name, (_, attr, count) in registry.items():

        model = models[name]

        x_full = getattr(full, attr)
        x_short = getattr(bounded, attr)

        assert x_full.shape == (1, count)
        assert x_short.shape == (1, count)
        assert list(x_full.columns) == list(x_short.columns)

        if hasattr(model, "feature_names_in_"):

            assert list(x_full.columns) == list(
                model.feature_names_in_
            )

            input_full = x_full
            input_short = x_short

        else:
            input_full = x_full.to_numpy()
            input_short = x_short.to_numpy()

        pred_full = model.predict(input_full)[0]
        pred_short = model.predict(input_short)[0]

        prob_full = model.predict_proba(input_full)[0]
        prob_short = model.predict_proba(input_short)[0]

        assert np.isfinite(prob_full).all()
        assert np.isfinite(prob_short).all()

        probability_error = float(
            np.max(np.abs(prob_full - prob_short))
        )

        row = {
            "Decision_Time": timestamp,
            "Model": name,
            "Reference_Prediction": pred_full,
            "Practical_Prediction": pred_short,
            "Class_Match": bool(pred_full == pred_short),
            "Probability_Match": bool(
                np.array_equal(prob_full, prob_short)
            ),
            "Max_Probability_Error": probability_error,
            "Reference_Confidence_Pct": float(
                np.max(prob_full) * 100
            ),
            "Practical_Confidence_Pct": float(
                np.max(prob_short) * 100
            ),
            "Confidence_Match": bool(
                np.max(prob_full) == np.max(prob_short)
            ),
            "Max_Feature_Error": float(
                np.max(np.abs(
                    x_full.to_numpy() - x_short.to_numpy()
                ))
            )
        }

        for j, cls in enumerate(model.classes_):
            row[f"Reference_P_{cls}"] = prob_full[j]
            row[f"Practical_P_{cls}"] = prob_short[j]

        results.append(row)

    print(f"Completed {i}/{len(timestamps)} | {timestamp}")

# 7. Consolidated results
report = pd.DataFrame(results)

summary = report.groupby("Model").agg(
    Tested=("Class_Match", "size"),
    Class_Matches=("Class_Match", "sum"),
    Probability_Matches=("Probability_Match", "sum"),
    Confidence_Matches=("Confidence_Match", "sum"),
    Max_Probability_Error=("Max_Probability_Error", "max"),
    Max_Feature_Error=("Max_Feature_Error", "max")
)

print("\n" + "=" * 70)
print("FROZEN ML PREDICTION PARITY RESULTS")
print("=" * 70)
print(summary.to_string())

# 8. Verify frozen model integrity
for name, (filename, _, _) in registry.items():
    assert sha256(MODEL_DIR / filename) == hashes[name]

print("\nModel fingerprints: UNCHANGED")

# 9. Final acceptance
passed = (
    len(report) == 36
    and report["Class_Match"].all()
    and report["Probability_Match"].all()
    and report["Confidence_Match"].all()
)

output = ROOT / "Stage46D_ML_Prediction_Parity.csv"

report.to_csv(output, index=False)

print("\nTotal model decisions:", len(report))
print("Class matches:", report["Class_Match"].sum())
print("Probability matches:", report["Probability_Match"].sum())
print("Confidence matches:", report["Confidence_Match"].sum())

print("\nSAMPLED PREDICTION PARITY:", "PASS" if passed else "FAIL")
print("Report:", output)

print("\nNew training: NO")
print("Original models modified: NO")
print("Original strategies modified: NO")
print("Additional NO_TRADE filter: NO")
print("Prospective evaluation: NO")
print("Production approval: NO")
