
from pathlib import Path

import numpy as np
import pandas as pd

from original_dl_features import (
    OriginalDLFeatureEngine
)

from original_dl_historical_test import (
    load_history
)

ROOT = Path(__file__).resolve().parent

DATA_PATH = (
    ROOT
    / "01_Raw_Market_Data"
    / "BTCUSD_15m.csv"
)

AUDIT_PATH = (
    ROOT
    / "Original_DL_Historical_Validation"
    / "Historical_Validation_Audit.csv"
)

OUTPUT_DIR = (
    ROOT
    / "Original_DL_Reconciliation"
)

INTERVAL = pd.Timedelta(minutes=15)

HISTORY_ROWS = 4096

TRAIN_CUTOFF = pd.Timestamp(
    "2026-03-28 00:00:00",
    tz="UTC"
)

# Diagnostic tolerances only.
# These do not authorize production inference.

RAW_ATOL = 1e-6
RAW_RTOL = 1e-6
ENCODED_ATOL = 1e-5


def compare_sequences(
    rolling,
    full,
    package,
    decision
):

    rolling_raw = rolling["raw_features"]
    full_raw = full["raw_features"]

    assert rolling_raw.shape == (64, 53)
    assert full_raw.shape == (64, 53)

    assert list(
        rolling_raw.columns
    ) == list(full_raw.columns)

    assert pd.DatetimeIndex(
        rolling["sequence_times"]
    ).equals(
        pd.DatetimeIndex(
            full["sequence_times"]
        )
    )

    records = []

    for feature in package["numeric_features"]:

        a = rolling_raw[
            feature
        ].to_numpy(dtype=np.float64)

        b = full_raw[
            feature
        ].to_numpy(dtype=np.float64)

        difference = np.abs(a - b)

        records.append({

            "Decision_Time": decision,

            "Feature": feature,

            "Feature_Type": "NUMERIC",

            "Max_Absolute_Difference":
                float(difference.max()),

            "Mean_Absolute_Difference":
                float(difference.mean()),

            "Mismatch_Rows":
                int(
                    (~np.isclose(
                        a,
                        b,
                        atol=RAW_ATOL,
                        rtol=RAW_RTOL
                    )).sum()
                ),

            "Tolerance_Match":
                bool(np.allclose(
                    a,
                    b,
                    atol=RAW_ATOL,
                    rtol=RAW_RTOL
                ))
        })

    for feature in package[
        "categorical_features"
    ]:

        a = rolling_raw[
            feature
        ].astype(str).to_numpy()

        b = full_raw[
            feature
        ].astype(str).to_numpy()

        mismatch = int((a != b).sum())

        records.append({

            "Decision_Time": decision,

            "Feature": feature,

            "Feature_Type": "CATEGORICAL",

            "Max_Absolute_Difference":
                np.nan,

            "Mean_Absolute_Difference":
                np.nan,

            "Mismatch_Rows": mismatch,

            "Tolerance_Match":
                mismatch == 0
        })

    a = rolling["sequence"]
    b = full["sequence"]

    assert a.shape == (1, 64, 62)
    assert b.shape == (1, 64, 62)

    assert np.isfinite(a).all()
    assert np.isfinite(b).all()

    encoded_difference = np.abs(
        a.astype(np.float64)
        - b.astype(np.float64)
    )

    feature_audit = pd.DataFrame(records)

    numeric_audit = feature_audit.loc[
        feature_audit["Feature_Type"].eq(
            "NUMERIC"
        )
    ]

    categorical_audit = feature_audit.loc[
        feature_audit["Feature_Type"].eq(
            "CATEGORICAL"
        )
    ]

    summary = {

        "Decision_Time": decision,

        "Rolling_History_Rows":
            rolling["history_rows"],

        "Full_History_Rows":
            full["history_rows"],

        "Numeric_Features_Matched":
            int(
                numeric_audit[
                    "Tolerance_Match"
                ].sum()
            ),

        "Categorical_Features_Matched":
            int(
                categorical_audit[
                    "Tolerance_Match"
                ].sum()
            ),

        "Categorical_Mismatch_Rows":
            int(
                categorical_audit[
                    "Mismatch_Rows"
                ].sum()
            ),

        "Encoded_Max_Difference":
            float(encoded_difference.max()),

        "Encoded_Mean_Difference":
            float(encoded_difference.mean()),

        "Encoded_Mismatch_Values":
            int(
                (
                    encoded_difference
                    > ENCODED_ATOL
                ).sum()
            ),

        "Encoded_Tolerance_Match":
            bool(
                np.all(
                    encoded_difference
                    <= ENCODED_ATOL
                )
            )
    }

    return summary, feature_audit


def inspect_preprocessing(package):

    print("\n--- PREPROCESSING PARAMETERS ---")

    means = np.asarray(
        package["means"],
        dtype=np.float64
    )

    scales = np.asarray(
        package["scales"],
        dtype=np.float64
    )

    variances = np.asarray(
        package["variances"],
        dtype=np.float64
    )

    assert means.shape == (48,)
    assert scales.shape == (48,)
    assert variances.shape == (48,)

    assert np.isfinite(means).all()
    assert np.isfinite(scales).all()
    assert np.isfinite(variances).all()

    assert (scales > 0).all()
    assert (variances >= 0).all()

    # Original saved statistics were rounded
    # to six decimal places.
    rounding_bound = 0.5e-6

    # Constant features may have scale=1.
    constant_mask = variances == 0

    parameter_audit = pd.DataFrame({

        "Feature":
            package["numeric_features"],

        "Recovered_Mean": means,

        "Recovered_Scale": scales,

        "Recovered_Variance": variances,

        "Scale_Squared": scales ** 2,

        "Scale_Variance_Difference":
            np.abs(scales ** 2 - variances),

        "Possible_Constant_Feature":
            constant_mask
    })

    # Bound the discrepancy caused by rounding
    # both scale and variance independently.

    allowed_difference = (
        2 * np.abs(scales) * rounding_bound
        + rounding_bound ** 2
        + rounding_bound
        + 1e-10
    )

    parameter_audit[
        "Rounding_Consistent"
    ] = (

        np.abs(
            scales ** 2 - variances
        ) <= allowed_difference

    ) | (

        constant_mask
        & np.isclose(scales, 1.0)

    )

    print("Numeric parameters:", len(means))

    print(
        "Categorical features:",
        len(package["categorical_features"])
    )

    print(
        "Scale/variance consistency:",
        int(
            parameter_audit[
                "Rounding_Consistent"
            ].sum()
        ),
        "/ 48"
    )

    print(
        "Parameter precision:",
        package.get(
            "parameter_precision",
            "UNKNOWN"
        )
    )

    print("Original scaler refitted: NO")
    print("Exact scaler recovered: NO")

    return parameter_audit


def main():

    print("=" * 70)
    print("STEP 9F.3C — DL RECONCILIATION")
    print("=" * 70)

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    if not AUDIT_PATH.exists():
        raise FileNotFoundError(AUDIT_PATH)

    history = load_history(DATA_PATH)

    audit = pd.read_csv(AUDIT_PATH)

    audit["Decision_Time"] = pd.to_datetime(
        audit["Decision_Time"],
        utc=True
    )

    selected = audit.loc[

        audit["Status"].eq("PASS")

        & audit["Decision_Time"].le(
            TRAIN_CUTOFF
        )

    ].copy()

    if selected.empty:

        raise RuntimeError(
            "No eligible TRAIN situations."
        )

    print("\n--- DIAGNOSTIC SCOPE ---")

    print("Historical rows:", len(history))

    print("Available start:", history["time"].min())

    print("DL TRAIN cutoff:", TRAIN_CUTOFF)

    print("Selected situations:", len(selected))

    print(
        "Excluded later situations:",
        len(audit) - len(selected)
    )

    engine = OriginalDLFeatureEngine()

    package = engine.package

    parameter_audit = inspect_preprocessing(
        package
    )

    summary_records = []
    feature_records = []

    print("\n--- HISTORY INITIALIZATION TEST ---")

    for decision in selected["Decision_Time"]:

        prefix = history.loc[

            history["time"] + INTERVAL
            <= decision

        ].copy().reset_index(drop=True)

        # Identify the last contiguous segment.
        # Never bridge missing candles.

        gaps = np.flatnonzero(

            prefix["time"]
            .diff()
            .iloc[1:]
            .ne(INTERVAL)
            .to_numpy()

        )

        if len(gaps):

            segment_start = int(gaps[-1] + 1)

            prefix = prefix.iloc[
                segment_start:
            ].reset_index(drop=True)

        if len(prefix) < HISTORY_ROWS:

            raise RuntimeError(
                f"Insufficient history: {decision}"
            )

        rolling_history = prefix.tail(
            HISTORY_ROWS
        ).copy()

        rolling_result = engine.build_sequence(
            rolling_history,
            decision
        )

        full_result = engine.build_sequence(
            prefix,
            decision
        )

        summary, details = compare_sequences(
            rolling_result,
            full_result,
            package,
            decision
        )

        summary_records.append(summary)
        feature_records.append(details)

        status = (
            "MATCH"
            if (
                summary[
                    "Numeric_Features_Matched"
                ] == 48

                and summary[
                    "Categorical_Features_Matched"
                ] == 5

                and summary[
                    "Encoded_Tolerance_Match"
                ]
            )
            else "DIFFERENCE"
        )

        print(
            f"[{status}] {decision}"
        )

        print(
            "  History rows:",
            summary["Rolling_History_Rows"],
            "vs",
            summary["Full_History_Rows"]
        )

        print(
            "  Numeric match:",
            summary["Numeric_Features_Matched"],
            "/ 48"
        )

        print(
            "  Categorical match:",
            summary["Categorical_Features_Matched"],
            "/ 5"
        )

        print(
            "  Encoded max difference:",
            f"{summary['Encoded_Max_Difference']:.10f}"
        )

    summary_df = pd.DataFrame(
        summary_records
    )

    features_df = pd.concat(
        feature_records,
        ignore_index=True
    )

    OUTPUT_DIR.mkdir(exist_ok=True)

    summary_df.to_csv(
        OUTPUT_DIR / "Initialization_Summary.csv",
        index=False
    )

    features_df.to_csv(
        OUTPUT_DIR / "Feature_Differences.csv",
        index=False
    )

    parameter_audit.to_csv(
        OUTPUT_DIR / "Preprocessing_Audit.csv",
        index=False
    )

    differences = features_df.loc[
        ~features_df["Tolerance_Match"]
    ]

    print("\n--- FEATURES WITH DIFFERENCES ---")

    if differences.empty:

        print("None within diagnostic tolerances.")

    else:

        print(
            differences.groupby("Feature")
            .agg(
                Affected_Tests=(
                    "Decision_Time",
                    "nunique"
                ),
                Total_Mismatches=(
                    "Mismatch_Rows",
                    "sum"
                ),
                Maximum_Difference=(
                    "Max_Absolute_Difference",
                    "max"
                )
            )
            .sort_values(
                "Total_Mismatches",
                ascending=False
            )
            .to_string()
        )

    print("\n" + "=" * 70)
    print("RECONCILIATION SUMMARY")
    print("=" * 70)

    print(
        "TRAIN situations compared:",
        len(summary_df)
    )

    print(
        "Encoded tolerance matches:",
        int(
            summary_df[
                "Encoded_Tolerance_Match"
            ].sum()
        ),
        "/",
        len(summary_df)
    )

    print(
        "Maximum encoded difference:",
        summary_df[
            "Encoded_Max_Difference"
        ].max()
    )

    print(
        "Categorical mismatches:",
        summary_df[
            "Categorical_Mismatch_Rows"
        ].sum()
    )

    print(
        "Preprocessing consistency:",
        int(
            parameter_audit[
                "Rounding_Consistent"
            ].sum()
        ),
        "/ 48"
    )

    print("Original full research history verified: NO")
    print("Exact original scaler recovered: NO")
    print("Original reference matrix compared: NO")
    print("Model weights modified: NO")
    print("Models retrained: NO")
    print("Strategies modified: NO")
    print("Additional NO_TRADE filters: NO")
    print("Production inference authorized: NO")

    print(
        "Output folder:",
        OUTPUT_DIR
    )

    print(
        "STATUS: RECONCILIATION AUDIT COMPLETED"
    )


if __name__ == "__main__":
    main()
