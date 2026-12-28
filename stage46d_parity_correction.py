import pandas as pd
import numpy as np

df = pd.read_csv("Stage46D_ML_Prediction_Parity.csv")

TOL = 1e-12

assert len(df) == 36
assert df.groupby("Model").size().to_dict() == {
    "Frozen25": 12,
    "Lag140": 12,
    "LagMomentum146": 12
}

df["Probability_Tolerance_Match"] = (
    np.isfinite(df["Max_Probability_Error"])
    & (df["Max_Probability_Error"] <= TOL)
)

df["Confidence_Tolerance_Match"] = np.isclose(
    df["Reference_Confidence_Pct"],
    df["Practical_Confidence_Pct"],
    rtol=0,
    atol=TOL * 100
)

df["Class_Verified"] = (
    df["Reference_Prediction"]
    == df["Practical_Prediction"]
)

print("=" * 65)
print("CORRECTED ML NUMERICAL PARITY")
print("=" * 65)

summary = df.groupby("Model").agg(
    Tested=("Model", "size"),
    Class_Matches=("Class_Verified", "sum"),
    Probability_Matches=("Probability_Tolerance_Match", "sum"),
    Confidence_Matches=("Confidence_Tolerance_Match", "sum")
)

print(summary.to_string())

passed = df[[
    "Class_Verified",
    "Probability_Tolerance_Match",
    "Confidence_Tolerance_Match"
]].all().all()

print("\nTolerance:", TOL)
print("Numerical Parity:", "PASS" if passed else "FAIL")

df.to_csv(
    "Stage46D_ML_Prediction_Parity_Corrected.csv",
    index=False
)

print("Original report preserved: YES")
print("Model execution repeated: NO")
print("New training: NO")
print("Model modifications: NO")
