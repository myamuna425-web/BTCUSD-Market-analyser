
from pathlib import Path
from datetime import datetime
import hashlib
import numpy as np
import pandas as pd

from dl_engine import (
    DLEngine,
    MODEL_REGISTRY,
    OBSERVED_CHECKPOINT_HASHES
)

from original_dl_features import (
    OriginalDLFeatureEngine
)

from original_dl_historical_test import (
    load_history
)

from original_dl_inference import (
    predict_target,
    TARGET_INDICES
)


# ============================================================
# 01. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

DATA_PATH = (
    ROOT
    / "01_Raw_Market_Data"
    / "BTCUSD_15m.csv"
)

OUTPUT_ROOT = (
    ROOT / "Original_DL_Historical_Inference"
)

HISTORY_ROWS = 4096

INTERVAL = pd.Timedelta(minutes=15)

TRAIN_CUTOFF = pd.Timestamp(
    "2026-03-28 00:00:00",
    tz="UTC"
)

TEST_TIMES = pd.to_datetime([
    "2025-12-05 05:00:00",
    "2025-12-24 16:15:00",
    "2026-01-13 03:30:00",
    "2026-02-01 15:00:00",
    "2026-02-21 02:15:00",
    "2026-03-12 13:45:00"
], utc=True)

ARCHITECTURES = ["GRU", "LSTM"]

KEYS = [
    "Configuration_ID",
    "Direction",
    "Offset_Points",
    "Validity_Bars",
    "Horizon_Bars"
]


# ============================================================
# 02. INTEGRITY FUNCTIONS
# ============================================================

def file_hash(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def weight_hash(model):

    digest = hashlib.sha256()

    for weight in model.get_weights():

        array = np.ascontiguousarray(weight)

        digest.update(
            str(array.shape).encode()
        )

        digest.update(
            str(array.dtype).encode()
        )

        digest.update(array.tobytes())

    return digest.hexdigest()


def locate_checkpoints():

    paths = {}

    research_root = (
        ROOT / "09_DL_Entry_Optimization"
    )

    for name, specification in MODEL_REGISTRY.items():

        candidates = [

            path

            for path in research_root.rglob(
                specification["filename"]
            )

            if specification["run_id"]
            in path.parts
        ]

        if len(candidates) != 1:

            raise RuntimeError(
                f"{name}: expected one original "
                f"checkpoint, found {len(candidates)}"
            )

        path = candidates[0]

        observed = file_hash(path)

        expected = OBSERVED_CHECKPOINT_HASHES[name]

        if observed != expected:

            raise RuntimeError(
                f"Checkpoint hash mismatch: {name}"
            )

        paths[name] = path

    return paths


# ============================================================
# 03. HISTORICAL SEQUENCE
# ============================================================

def build_historical_sequence(
    history,
    feature_engine,
    decision_time
):

    if decision_time > TRAIN_CUTOFF:

        raise ValueError(
            "Outside permitted TRAIN period"
        )

    prefix = history.loc[

        history["time"] + INTERVAL
        <= decision_time

    ].copy()

    prefix = prefix.sort_values(
        "time"
    ).reset_index(drop=True)

    window = prefix.tail(
        HISTORY_ROWS
    ).copy()

    if len(window) != HISTORY_ROWS:

        raise ValueError(
            "Insufficient historical candles"
        )

    if not window["time"].diff().iloc[1:].eq(
        INTERVAL
    ).all():

        raise ValueError(
            "Historical candle gap detected"
        )

    if (
        window["time"].iloc[-1] + INTERVAL
        != decision_time
    ):

        raise ValueError(
            "Incorrect decision endpoint"
        )

    result = feature_engine.build_sequence(
        window,
        decision_time
    )

    sequence = result["sequence"]

    if sequence.shape != (1, 64, 62):

        raise ValueError(
            f"Invalid sequence: {sequence.shape}"
        )

    if sequence.dtype != np.float32:

        raise ValueError(
            "Invalid sequence dtype"
        )

    if not np.isfinite(sequence).all():

        raise ValueError(
            "Non-finite market sequence"
        )

    return sequence


# ============================================================
# 04. MAIN INFERENCE
# ============================================================

def main():

    print("=" * 70)
    print("STEP 9F.5B — HISTORICAL DL INFERENCE")
    print("=" * 70)

    if not DATA_PATH.exists():

        raise FileNotFoundError(DATA_PATH)

    print("\n--- DIAGNOSTIC SCOPE ---")

    print("Historical situations:", len(TEST_TIMES))
    print("Architectures: GRU, LSTM")
    print("Original models: 10")
    print("Configurations per situation: 210")
    print("TRAIN cutoff:", TRAIN_CUTOFF)
    print("Production inference: DISABLED")

    # --------------------------------------------------------
    # Verify checkpoint files before loading
    # --------------------------------------------------------

    print("\n--- ORIGINAL CHECKPOINT VERIFICATION ---")

    checkpoint_paths = locate_checkpoints()

    file_hashes_before = {

        name: file_hash(path)

        for name, path in checkpoint_paths.items()
    }

    print(
        "Checkpoint hashes verified:",
        len(file_hashes_before)
    )

    # --------------------------------------------------------
    # Load original trained models
    # --------------------------------------------------------

    engine = DLEngine(
        project_root=ROOT,
        trusted_local_models=True
    )

    engine.load_models()

    models = engine.models

    if set(models) != set(MODEL_REGISTRY):

        raise RuntimeError(
            "Original model registry mismatch"
        )

    weights_before = {

        name: weight_hash(model)

        for name, model in models.items()
    }

    print("Original models loaded:", len(models))

    # --------------------------------------------------------
    # Load historical market data
    # --------------------------------------------------------

    history = load_history(DATA_PATH)

    history["time"] = pd.to_datetime(
        history["time"],
        utc=True
    )

    # Exclude candles closing after TRAIN cutoff.

    history = history.loc[

        history["time"] + INTERVAL
        <= TRAIN_CUTOFF

    ].copy()

    feature_engine = OriginalDLFeatureEngine()

    print("TRAIN history rows:", len(history))

    predictions = []
    audit = []

    # --------------------------------------------------------
    # Run historical inference
    # --------------------------------------------------------

    for test_id, decision_time in enumerate(
        TEST_TIMES,
        start=1
    ):

        print("\n" + "-" * 70)

        print(
            f"SITUATION {test_id}/6:",
            decision_time
        )

        sequence = build_historical_sequence(
            history,
            feature_engine,
            decision_time
        )

        for architecture in ARCHITECTURES:

            combined = None

            for target in TARGET_INDICES:

                name = f"{architecture}_{target}"

                frame = predict_target(
                    models[name],
                    sequence,
                    target
                )

                if len(frame) != 210:

                    raise RuntimeError(
                        f"{name}: candidate loss"
                    )

                frame = frame.drop(
                    columns=[
                        "Diagnostic_Only",
                        "Production_Ready"
                    ]
                )

                if combined is None:

                    combined = frame.copy()

                else:

                    combined = combined.merge(
                        frame,
                        on=KEYS,
                        how="inner",
                        validate="one_to_one"
                    )

                if len(combined) != 210:

                    raise RuntimeError(
                        "Configuration alignment failed"
                    )

                audit.append({

                    "Test_ID": test_id,

                    "Decision_Time": decision_time,

                    "Architecture": architecture,

                    "Target": target,

                    "Configurations": len(frame),

                    "Status": "PASS"
                })

                print(
                    f"[PASS] {name}: "
                    f"{len(frame)} configurations"
                )

            combined.insert(
                0,
                "Architecture",
                architecture
            )

            combined.insert(
                0,
                "Decision_Time",
                decision_time
            )

            combined.insert(
                0,
                "Test_ID",
                test_id
            )

            combined["Diagnostic_Only"] = True

            combined["Production_Ready"] = False

            combined["Exact_Parity_Verified"] = False

            predictions.append(combined)

    # ========================================================
    # 05. CONSOLIDATE RESULTS
    # ========================================================

    result_df = pd.concat(
        predictions,
        ignore_index=True
    )

    audit_df = pd.DataFrame(audit)

    assert len(result_df) == 2520

    assert len(audit_df) == 60

    assert audit_df["Status"].eq("PASS").all()

    assert not result_df.duplicated(

        subset=[
            "Test_ID",
            "Architecture",
            "Configuration_ID"
        ]

    ).any()

    numeric = result_df.select_dtypes(
        include=[np.number]
    )

    assert np.isfinite(
        numeric.to_numpy()
    ).all()

    # ========================================================
    # 06. FINAL MODEL INTEGRITY
    # ========================================================

    file_hashes_after = {

        name: file_hash(path)

        for name, path in checkpoint_paths.items()
    }

    weights_after = {

        name: weight_hash(model)

        for name, model in models.items()
    }

    assert file_hashes_before == file_hashes_after

    assert weights_before == weights_after

    print("\n--- MODEL INTEGRITY ---")
    print("[PASS] All checkpoint files unchanged")
    print("[PASS] All runtime weights unchanged")

    # ========================================================
    # 07. PREDICTION SUMMARY
    # ========================================================

    columns = [

        "Entry_Touched",

        "Net_R",

        "Pre_Target_Depth_ATR",

        "Target_Reached"
    ]

    summary_df = (

        result_df.groupby(
            "Architecture"
        )[columns]

        .agg(["min", "mean", "max"])

    )

    print("\n--- PREDICTION DISTRIBUTION ---")

    print(summary_df.round(6).to_string())

    print("\n--- EXECUTION CLASS INDICES ---")

    class_counts = pd.crosstab(

        result_df["Architecture"],

        result_df["Execution_Class_Index"]
    )

    print(class_counts.to_string())

    # ========================================================
    # 08. SAVE DIAGNOSTIC EVIDENCE
    # ========================================================

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = OUTPUT_ROOT / run_id

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    result_df.to_csv(

        output_dir / "Historical_DL_Predictions.csv",

        index=False
    )

    audit_df.to_csv(

        output_dir / "Historical_DL_Inference_Audit.csv",

        index=False
    )

    summary_df.to_csv(

        output_dir / "Prediction_Distribution.csv"
    )

    class_counts.to_csv(

        output_dir / "Execution_Class_Counts.csv"
    )

    # ========================================================
    # 09. FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 70)

    print("HISTORICAL INFERENCE SUMMARY")

    print("=" * 70)

    print("Historical situations: 6/6")

    print("Original models: 10/10")

    print("Model-situation checks: 60/60")

    print("GRU configuration records: 1260")

    print("LSTM configuration records: 1260")

    print("Total records:", len(result_df))

    print("Configurations removed: 0")

    print("Checkpoint files modified: NO")

    print("Runtime weights modified: NO")

    print("Models retrained: NO")

    print("Strategies modified: NO")

    print("Additional NO_TRADE filters: NO")

    print("Direction override: NO")

    print("Execution class names verified: NO")

    print("Exact original scaler recovered: NO")

    print("Original numerical parity verified: NO")

    print("Profitability verified: NO")

    print("Production inference authorized: NO")

    print("Output folder:", output_dir)

    print("STATUS: DIAGNOSTIC INFERENCE COMPLETED")


if __name__ == "__main__":
    main()
