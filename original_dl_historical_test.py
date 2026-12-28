
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

from original_dl_features import (
    OriginalDLFeatureEngine
)

ROOT = Path(__file__).resolve().parent

INTERVAL = pd.Timedelta(minutes=15)
HISTORY_ROWS = 4096
TEST_COUNT = 12

REQUIRED_COLUMNS = [
    "time", "open", "high",
    "low", "close", "volume"
]


def locate_history():

    candidates = sorted(
        ROOT.rglob("BTCUSD_15m.csv")
    )

    if not candidates:
        raise FileNotFoundError(
            "BTCUSD_15m.csv not found."
        )

    if len(candidates) > 1:

        print("\nMultiple historical files found:")

        for i, path in enumerate(candidates, 1):
            print(f"{i}. {path}")

        selection = int(
            input("Select original historical file: ")
        )

        if not 1 <= selection <= len(candidates):
            raise ValueError("Invalid file selection.")

        return candidates[selection - 1]

    return candidates[0]


def load_history(path):

    df = pd.read_csv(path)

    df.columns = [
        str(col).strip().lower()
        for col in df.columns
    ]

    if "time" not in df.columns:

        for alias in [
            "timestamp",
            "datetime",
            "date",
            "open_time"
        ]:

            if alias in df.columns:

                df = df.rename(
                    columns={alias: "time"}
                )

                break

    missing = set(REQUIRED_COLUMNS) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    df = df[REQUIRED_COLUMNS].copy()

    if pd.api.types.is_numeric_dtype(df["time"]):

        magnitude = df["time"].abs().median()

        if magnitude >= 1e17:
            unit = "ns"
        elif magnitude >= 1e14:
            unit = "us"
        elif magnitude >= 1e11:
            unit = "ms"
        else:
            unit = "s"

        df["time"] = pd.to_datetime(
            df["time"],
            unit=unit,
            utc=True,
            errors="raise"
        )

    else:

        df["time"] = pd.to_datetime(
            df["time"],
            utc=True,
            errors="raise"
        )

    if df["time"].isna().any():
        raise ValueError("Invalid timestamps.")

    if df["time"].duplicated().any():
        raise ValueError("Duplicate timestamps detected.")

    df = df.sort_values(
        "time"
    ).reset_index(drop=True)

    for col in REQUIRED_COLUMNS[1:]:

        df[col] = pd.to_numeric(
            df[col],
            errors="raise"
        )

    if not np.isfinite(
        df[REQUIRED_COLUMNS[1:]].to_numpy()
    ).all():

        raise ValueError("Nonfinite market data.")

    return df


def select_test_positions(history):

    # Select only the previously established
    # TRAIN date range, not sealed test data.

    train_cutoff = pd.Timestamp(
        "2026-07-07 10:00:00",
        tz="UTC"
    )

    eligible = np.flatnonzero(
        (
            history["time"] + INTERVAL
            <= train_cutoff
        ).to_numpy()
    )

    eligible = eligible[
        eligible >= HISTORY_ROWS - 1
    ]

    valid_positions = []

    for pos in eligible:

        start = pos - HISTORY_ROWS + 1

        elapsed = (
            history["time"].iloc[pos]
            - history["time"].iloc[start]
        )

        if elapsed == (
            HISTORY_ROWS - 1
        ) * INTERVAL:

            valid_positions.append(pos)

    if len(valid_positions) < TEST_COUNT:

        raise RuntimeError(
            "Insufficient contiguous TRAIN history."
        )

    indices = np.linspace(
        0,
        len(valid_positions) - 1,
        TEST_COUNT,
        dtype=int
    )

    return [
        valid_positions[i]
        for i in indices
    ]


def validate_sequence(
    result, engine, decision
):

    sequence = result["sequence"]

    raw = result["raw_features"]

    times = pd.Series(
        result["sequence_times"]
    )

    source = result["source_times"]

    checks = {

        "Raw_Shape":
            raw.shape == (64, 53),

        "Encoded_Shape":
            sequence.shape == (1, 64, 62),

        "Float32":
            sequence.dtype == np.float32,

        "Finite":
            np.isfinite(sequence).all(),

        "Feature_Order":
            list(raw.columns)
            == engine.package["raw_features"],

        "Endpoint":
            times.iloc[-1] == decision,

        "Continuity":
            times.diff().dropna().eq(
                INTERVAL
            ).all(),

        "1H_Alignment":
            source["1H_Source_Close"].eq(
                source["Decision_Time"].dt.floor("1h")
            ).all(),

        "4H_Alignment":
            source["4H_Source_Close"].eq(
                source["Decision_Time"].dt.floor("4h")
            ).all(),

        "No_Future_Context":
            (
                source["1H_Source_Close"]
                <= source["Decision_Time"]
            ).all()
            and (
                source["4H_Source_Close"]
                <= source["Decision_Time"]
            ).all(),

        "Diagnostic_Only":
            not result["production_ready"]
    }

    # Independently reconstruct the encoding.

    package = engine.package

    numeric = raw[
        package["numeric_features"]
    ].to_numpy(dtype=np.float64)

    numeric_encoded = (
        numeric - np.asarray(package["means"])
    ) / np.asarray(package["scales"])

    blocks = [numeric_encoded]

    for feature in package["categorical_features"]:

        categories = np.asarray(
            package["categories"][feature]
        )

        values = raw[feature].to_numpy()

        block = (
            values[:, None]
            == categories[None, :]
        ).astype(np.float32)

        blocks.append(block)

    independent = np.concatenate(
        blocks,
        axis=1
    ).astype(np.float32)

    checks["Independent_Encoding"] = np.allclose(
        sequence[0],
        independent,
        rtol=1e-6,
        atol=1e-6
    )

    return checks


def main():

    print("=" * 70)
    print("ORIGINAL DL HISTORICAL MARKET VALIDATION")
    print("=" * 70)

    path = locate_history()

    history = load_history(path)

    print("\n--- HISTORICAL DATA ---")
    print("File:", path)
    print("Rows:", len(history))
    print("Start:", history["time"].min())
    print("End:", history["time"].max())

    print(
        "SHA256:",
        hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    )

    engine = OriginalDLFeatureEngine()

    positions = select_test_positions(history)

    records = []
    feature_records = []
    sequences = []
    successful_times = []

    print("\n--- HISTORICAL SEQUENCE TESTS ---")

    for test_id, pos in enumerate(positions, 1):

        decision = (
            history["time"].iloc[pos] + INTERVAL
        )

        window = history.iloc[
            pos - HISTORY_ROWS + 1:pos + 1
        ].copy()

        try:

            result = engine.build_sequence(
                window,
                decision
            )

            checks = validate_sequence(
                result,
                engine,
                decision
            )

            passed = sum(
                bool(value)
                for value in checks.values()
            )

            total = len(checks)

            status = (
                "PASS"
                if passed == total
                else "FAIL"
            )

            unknown = sum(
                result["unknown_categories"].values()
            )

            print(
                f"[{status}] Test {test_id:02d} | "
                f"{decision} | "
                f"Checks: {passed}/{total} | "
                f"Unknown categories: {unknown}"
            )

            record = {
                "Test_ID": test_id,
                "Decision_Time": decision,
                "Status": status,
                "Checks_Passed": passed,
                "Checks_Total": total,
                "Unknown_Categories": unknown
            }

            record.update(checks)

            records.append(record)

            if status == "PASS":

                sequences.append(
                    result["sequence"][0]
                )

                successful_times.append(
                    decision.isoformat()
                )

                features = result[
                    "raw_features"
                ].copy()

                features.insert(
                    0,
                    "Feature_Time",
                    result["sequence_times"]
                )

                features.insert(
                    0,
                    "Test_ID",
                    test_id
                )

                feature_records.append(features)

            else:

                print(
                    "Failed checks:",
                    [
                        name
                        for name, value in checks.items()
                        if not value
                    ]
                )

        except Exception as exc:

            print(
                f"[FAIL] Test {test_id:02d}: {exc}"
            )

            records.append({
                "Test_ID": test_id,
                "Decision_Time": decision,
                "Status": "FAIL",
                "Checks_Passed": 0,
                "Checks_Total": 12,
                "Error": str(exc)
            })

    audit = pd.DataFrame(records)

    passed_tests = int(
        audit["Status"].eq("PASS").sum()
    )

    total_passed = int(
        audit["Checks_Passed"].sum()
    )

    total_checks = int(
        audit["Checks_Total"].sum()
    )

    output_dir = (
        ROOT / "Original_DL_Historical_Validation"
    )

    output_dir.mkdir(exist_ok=True)

    audit.to_csv(
        output_dir / "Historical_Validation_Audit.csv",
        index=False
    )

    if feature_records:

        pd.concat(
            feature_records,
            ignore_index=True
        ).to_csv(
            output_dir / "Historical_Raw_Features.csv",
            index=False
        )

    if sequences:

        matrix = np.stack(
            sequences
        ).astype(np.float32)

        np.savez_compressed(
            output_dir / "Historical_DL_Sequences.npz",
            X=matrix,
            decision_times=np.asarray(successful_times),
            feature_names=np.asarray(
                engine.package["encoded_features"]
            )
        )

        print("\nSaved sequence shape:", matrix.shape)

    print("\n" + "=" * 70)
    print("HISTORICAL VALIDATION SUMMARY")
    print("=" * 70)

    print("Historical tests:", len(audit))
    print("Passed tests:", passed_tests)
    print("Failed tests:", len(audit) - passed_tests)

    print(
        "Validation checks:",
        total_passed,
        "/",
        total_checks
    )

    print("Original historical reference compared: NO")
    print("Independent encoding verified: SEE AUDIT")
    print("Original model inference executed: NO")
    print("Models retrained: NO")
    print("Strategies modified: NO")
    print("Additional trade filters: NO")
    print("Exact historical parity: PENDING")
    print("Production inference authorized: NO")
    print("Output folder:", output_dir)

    print(
        "STATUS:",
        "HISTORICAL STRUCTURAL VALIDATION PASSED"
        if passed_tests == TEST_COUNT
        else "REVIEW REQUIRED"
    )

    if passed_tests != TEST_COUNT:
        raise RuntimeError(
            "Historical validation incomplete."
        )


if __name__ == "__main__":
    main()
