
from pathlib import Path
from io import StringIO
import json
import hashlib
import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent

LOOKBACK = 64
NUMERIC_WIDTH = 48
CATEGORICAL_WIDTH = 5
ENCODED_WIDTH = 62


def recover_preprocessing(notebook_path):

    notebook_path = Path(notebook_path)
    notebook_bytes = notebook_path.read_bytes()
    notebook = json.loads(notebook_bytes)

    numeric_table = None
    category_table = None
    source_cell = None

    for index, cell in enumerate(notebook["cells"]):

        source = "".join(cell.get("source", []))

        if not all(marker in source for marker in [
            "dl_final_preprocessor.fit(",
            "dl_scaler_audit_df.round(6)",
            "dl_category_audit_df"
        ]):
            continue

        for output in cell.get("outputs", []):

            html = output.get("data", {}).get("text/html")

            if not html:
                continue

            html = "".join(html)

            for table in pd.read_html(StringIO(html)):

                columns = set(table.columns)

                if {
                    "Feature",
                    "Scaler_Mean",
                    "Scaler_Variance",
                    "Scale"
                }.issubset(columns):
                    numeric_table = table.copy()

                if {
                    "Feature",
                    "Learned_Categories",
                    "Categories"
                }.issubset(columns):
                    category_table = table.copy()

        if numeric_table is not None and category_table is not None:
            source_cell = index
            break

    if numeric_table is None or category_table is None:
        raise RuntimeError(
            "Complete saved preprocessing tables not found."
        )

    numeric_features = numeric_table["Feature"].astype(str).tolist()

    categorical_features = (
        category_table["Feature"].astype(str).tolist()
    )

    means = numeric_table["Scaler_Mean"].to_numpy(
        dtype=np.float64
    )

    variances = numeric_table["Scaler_Variance"].to_numpy(
        dtype=np.float64
    )

    scales = numeric_table["Scale"].to_numpy(
        dtype=np.float64
    )

    categories = {}

    for _, row in category_table.iterrows():

        feature = str(row["Feature"])

        values = [
            value.strip()
            for value in str(row["Categories"]).split(",")
        ]

        if len(values) != int(row["Learned_Categories"]):
            raise RuntimeError(
                f"Category count mismatch: {feature}"
            )

        categories[feature] = values

    encoded_features = [
        f"numeric__{name}"
        for name in numeric_features
    ]

    for feature in categorical_features:
        encoded_features.extend([
            f"categorical__{feature}_{value}"
            for value in categories[feature]
        ])

    raw_features = numeric_features + categorical_features

    checks = {
        "48 numerical features":
            len(numeric_features) == 48,

        "5 categorical features":
            len(categorical_features) == 5,

        "53 unique raw features":
            len(set(raw_features)) == 53,

        "14 categorical encoded columns":
            sum(map(len, categories.values())) == 14,

        "62 unique encoded features":
            len(set(encoded_features)) == 62,

        "Finite numerical means":
            np.isfinite(means).all(),

        "Finite nonnegative variances":
            np.isfinite(variances).all()
            and (variances >= 0).all(),

        "Finite positive scales":
            np.isfinite(scales).all()
            and (scales > 0).all(),

        "Unique categories":
            all(
                len(values) == len(set(values))
                for values in categories.values()
            )
    }

    for name, passed in checks.items():
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")

    if not all(checks.values()):
        raise RuntimeError(
            "Preprocessing recovery validation failed."
        )

    package = {
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "raw_features": raw_features,
        "encoded_features": encoded_features,
        "means": means,
        "variances": variances,
        "scales": scales,
        "categories": categories,
        "lookback": LOOKBACK,
        "input_width": ENCODED_WIDTH,
        "source_notebook": notebook_path.name,
        "source_cell_index": source_cell,
        "source_sha256": hashlib.sha256(
            notebook_bytes
        ).hexdigest(),
        "parameter_precision": "ROUNDED_6_DECIMALS",
        "exact_parity_verified": False,
        "diagnostic_only": True,
        "production_ready": False
    }

    print("\n--- RECOVERED NUMERICAL PARAMETERS ---")

    print(
        numeric_table[
            ["Feature", "Scaler_Mean", "Scale"]
        ].to_string(index=False)
    )

    print("\n--- RECOVERED CATEGORIES ---")

    for feature, values in categories.items():
        print(feature, ":", values)

    return package


def transform_features(frame, package):

    required = package["raw_features"]

    missing = [
        name for name in required
        if name not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"Missing features: {missing}"
        )

    if frame[required].isna().any().any():
        raise ValueError("Missing feature values.")

    numeric = frame[
        package["numeric_features"]
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(numeric).all():
        raise ValueError("Nonfinite numerical inputs.")

    numeric = (
        numeric - package["means"]
    ) / package["scales"]

    blocks = [numeric]

    for feature in package["categorical_features"]:

        values = frame[feature].to_numpy()

        for category in package["categories"][feature]:

            blocks.append(
                (values == category)
                .astype(np.float32)
                .reshape(-1, 1)
            )

    encoded = np.concatenate(
        blocks, axis=1
    ).astype(np.float32)

    if encoded.shape[1] != ENCODED_WIDTH:
        raise RuntimeError("Encoded width mismatch.")

    if not np.isfinite(encoded).all():
        raise RuntimeError("Nonfinite encoded values.")

    return encoded


def self_test(package):

    sample = pd.DataFrame({
        feature: np.repeat(mean, LOOKBACK)
        for feature, mean in zip(
            package["numeric_features"],
            package["means"]
        )
    })

    for feature, values in package["categories"].items():
        sample[feature] = values[0]

    encoded = transform_features(sample, package)
    sequence = encoded[np.newaxis, :, :]

    checks = {
        "Sequence shape (1, 64, 62)":
            sequence.shape == (1, 64, 62),

        "Float32 input":
            sequence.dtype == np.float32,

        "Finite sequence":
            np.isfinite(sequence).all(),

        "Mean-centered numerical values":
            np.allclose(encoded[:, :48], 0),

        "Five active categorical values per row":
            np.all(encoded[:, 48:].sum(axis=1) == 5)
    }

    print("\n--- SYNTHETIC PREPROCESSING TEST ---")

    for name, passed in checks.items():
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")

    if not all(checks.values()):
        raise RuntimeError("Synthetic test failed.")

    print("Sequence shape:", sequence.shape)
    print("Synthetic checks:", sum(checks.values()), "/", len(checks))


def main():

    print("=" * 70)
    print("ORIGINAL DL PREPROCESSING RECOVERY")
    print("=" * 70)

    notebook = ROOT / "BTCUSD_DL_Entry_Optimization.ipynb"

    if not notebook.exists():
        raise FileNotFoundError(notebook)

    package = recover_preprocessing(notebook)

    self_test(package)

    output = ROOT / "Original_DL_Preprocessing_62_Diagnostic.joblib"

    if output.exists():
        raise FileExistsError(
            f"Existing artifact preserved: {output}"
        )

    with output.open("xb") as file:
        joblib.dump(package, file)

    print("\n" + "=" * 70)
    print("RECOVERY SUMMARY")
    print("=" * 70)

    print("Numerical features: 48")
    print("Categorical features: 5")
    print("Encoded features: 62")
    print("Lookback: 64")
    print("Output:", output)
    print("Notebook executed: NO")
    print("Scaler refitted: NO")
    print("Encoder refitted: NO")
    print("Neural networks retrained: NO")
    print("Original models modified: NO")
    print("Exact preprocessing parity: PENDING")
    print("Production inference authorized: NO")
    print("STATUS: DIAGNOSTIC RECOVERY COMPLETED")


if __name__ == "__main__":
    main()
