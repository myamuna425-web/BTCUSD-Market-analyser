# ============================================================
# STEP 9H.6C — MODEL INTEGRITY AND FUTURE-DATA ISOLATION
# ============================================================

from pathlib import Path
from contextlib import redirect_stdout
import hashlib
import io
import math
import time

import numpy as np
import pandas as pd

from consolidated_decision import ConsolidatedDecisionEngine
from combined_original_dl import corrected_history


ROOT = Path(__file__).resolve().parent

ATOL = 1e-6
RTOL = 1e-7

START = time.perf_counter()


# ============================================================
# 01. VALIDATION HELPERS
# ============================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def file_hash(path):

    with path.open("rb") as file:

        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


# ============================================================
# 02. MODEL ARTIFACT FINGERPRINTS
# ============================================================

def model_fingerprints():

    model_dirs = [

        ROOT / "05_ML_Training_And_Models",

        ROOT / "BTCUSD_V3_Integration" / "02_Models"

    ]

    # Include other saved model directories.

    for path in ROOT.iterdir():

        if path.is_dir():

            if "model" in path.name.lower():

                model_dirs.append(path)

    model_dirs = list(
        dict.fromkeys(model_dirs)
    )

    files = set()

    for folder in model_dirs:

        if not folder.is_dir():
            continue

        for path in folder.rglob("*"):

            if not path.is_file():
                continue

            if path.suffix.lower() in {

                ".keras",
                ".h5",
                ".hdf5",
                ".joblib",
                ".pkl",
                ".onnx"

            }:

                files.add(path.resolve())

    require(
        len(files) > 0,
        "No saved model artifacts discovered"
    )

    return {

        str(path.relative_to(ROOT)): file_hash(path)

        for path in sorted(files)

    }


# ============================================================
# 03. NUMERICAL COMPARISON
# ============================================================

def compare_values(left, right, location="root"):

    if isinstance(left, pd.DataFrame):

        require(
            isinstance(right, pd.DataFrame),
            f"DataFrame type mismatch: {location}"
        )

        pd.testing.assert_frame_equal(

            left,

            right,

            check_exact=False,

            atol=ATOL,

            rtol=RTOL

        )

        return

    if isinstance(left, np.ndarray):

        np.testing.assert_allclose(

            left,

            right,

            atol=ATOL,

            rtol=RTOL,

            equal_nan=True

        )

        return

    if isinstance(left, dict):

        require(
            isinstance(right, dict),
            f"Dictionary mismatch: {location}"
        )

        require(
            left.keys() == right.keys(),
            f"Dictionary keys changed: {location}"
        )

        for key in left:

            compare_values(

                left[key],

                right[key],

                f"{location}.{key}"

            )

        return

    if isinstance(left, (list, tuple)):

        require(
            len(left) == len(right),
            f"Sequence length changed: {location}"
        )

        for index, (a, b) in enumerate(
            zip(left, right)
        ):

            compare_values(
                a, b,
                f"{location}[{index}]"
            )

        return

    if isinstance(left, (float, np.floating)):

        require(

            math.isclose(

                float(left),

                float(right),

                abs_tol=ATOL,

                rel_tol=RTOL

            )

            or (

                math.isnan(float(left))

                and math.isnan(float(right))

            ),

            f"Numeric mismatch: {location}"

        )

        return

    require(
        left == right,
        f"Value mismatch: {location}"
    )


# ============================================================
# 04. SYNTHETIC FUTURE CANDLES
# ============================================================

def create_future_candles(history, decision_time):

    decision = pd.Timestamp(decision_time)

    future = pd.concat(

        [history.tail(1).copy()] * 8,

        ignore_index=True

    )

    times = pd.date_range(

        start=decision,

        periods=8,

        freq="15min"

    )

    if pd.api.types.is_numeric_dtype(
        history["time"]
    ):

        future["time"] = [

            int(t.timestamp())

            for t in times

        ]

    else:

        future["time"] = times

    reference = float(
        history.iloc[-1]["close"]
    )

    # Extreme but valid future market movements.

    multipliers = np.array([

        1.20, 0.80, 1.30, 0.70,

        1.40, 0.60, 1.50, 0.50

    ])

    prices = reference * multipliers

    future["open"] = prices

    future["close"] = prices * 1.01

    future["high"] = prices * 1.03

    future["low"] = prices * 0.97

    future["volume"] = 1000000.0

    return future


# ============================================================
# 05. EXTRACT COMPARABLE ENGINE OUTPUTS
# ============================================================

def extract_outputs(result):

    final = result["consolidated_decision"]

    require(

        final["decision"] != "ANALYSIS_UNAVAILABLE",

        final.get("reason", "Analysis unavailable")

    )

    combined = result["combined_analysis"]

    optimization = combined["trade_optimization"]

    original_dl = combined["original_dl_analysis"]

    return {

        "decision": final,

        "ml_predictions":
            combined["ml_analysis"]["predictions"],

        "original_setup":
            combined["original_setup"],

        "original_dl_predictions":
            original_dl["predictions"],

        "selected_candidate":
            optimization["selected"],

        "candidate_count":
            optimization["candidate_count"],

        "candidates":
            optimization["candidates"],

        "ranked_candidates":
            optimization["ranked"]

    }


# ============================================================
# 06. COMPLETE INTEGRITY AUDIT
# ============================================================

def main():

    print("=" * 65)

    print(
        "STEP 9H.6C - ENGINE INTEGRITY AND DATA ISOLATION"
    )

    print("=" * 65)

    checks = []

    def check(name, condition):

        require(
            bool(condition),
            f"FAIL: {name}"
        )

        checks.append(name)

    # --------------------------------------------------------
    # A. Model fingerprint before inference
    # --------------------------------------------------------

    before = model_fingerprints()

    check(
        "Saved model artifacts discovered",
        len(before) > 0
    )

    print(
        "Saved artifacts fingerprinted:",
        len(before)
    )

    with redirect_stdout(io.StringIO()):

        engine = ConsolidatedDecisionEngine(

            ROOT,

            trusted_local_models=True

        )

    opportunities = 0

    total_runs = 0

    # --------------------------------------------------------
    # B. BUY and SELL validation
    # --------------------------------------------------------

    for direction in ("BUY", "SELL"):

        history, decision = corrected_history(
            direction
        )

        original_history = history.copy(
            deep=True
        )

        future = create_future_candles(
            history,
            decision
        )

        incomplete_history = pd.concat(

            [history, future.iloc[:1]],

            ignore_index=True

        )

        future_history = pd.concat(

            [history, future],

            ignore_index=True

        )

        # ----------------------------------------------------
        # Run 1 — Baseline
        # ----------------------------------------------------

        baseline = engine.analyze(
            history,
            decision
        )

        total_runs += 1

        reference = extract_outputs(
            baseline
        )

        final = baseline["consolidated_decision"]

        combined = baseline["combined_analysis"]

        prefix = direction + " | "

        check(

            prefix + "Original direction",

            final["decision"] == direction

        )

        check(

            prefix + "Strategy authority",

            final["decision"]
            == final["strategy_direction"]

        )

        check(

            prefix + "Original opportunity preserved",

            final["original_opportunity"]
            and final["trade_setup"] is not None

        )

        opportunities += 1

        check(

            prefix + "Three ML models",

            set(
                combined["ml_analysis"]["predictions"]
            ) == {

                "Frozen25",
                "Lag140",
                "LagMomentum146"

            }

        )

        check(

            prefix + "Ten original DL models",

            combined["original_dl_analysis"][
                "model_count"
            ] == 10

        )

        check(

            prefix + "Original DL sequence shape",

            tuple(
                combined["original_dl_analysis"][
                    "sequence_shape"
                ]
            ) in {

                (64, 62),
                (1, 64, 62)

            }

        )

        check(

            prefix + "Behavioural sequence shape",

            tuple(
                combined["trade_optimization"][
                    "sequence_shape"
                ]
            ) in {

                (64, 38),
                (1, 64, 38)

            }

        )

        check(

            prefix + "Risk cap preserved",

            final["trade_setup"]["risk_points"]

            <=

            final["trade_setup"][
                "original_risk_points"
            ] + ATOL

        )

        check(

            prefix + "No additional filters",

            not final["additional_no_trade_filter"]

        )

        check(

            prefix + "No direction override",

            not final["dl_direction_override"]

        )

        check(

            prefix + "Production protected",

            not final["trade_authorized"]

            and not final["production_ready"]

        )

        # ----------------------------------------------------
        # Run 2 — Identical input
        # ----------------------------------------------------

        repeated = engine.analyze(
            history,
            decision
        )

        total_runs += 1

        compare_values(

            reference,

            extract_outputs(repeated),

            prefix + "Repeatability"

        )

        check(

            prefix + "Repeated inference consistent",

            True

        )

        del repeated

        # ----------------------------------------------------
        # Run 3 — Incomplete candle
        # ----------------------------------------------------

        incomplete = engine.analyze(

            incomplete_history,

            decision

        )

        total_runs += 1

        compare_values(

            reference,

            extract_outputs(incomplete),

            prefix + "Incomplete candle isolation"

        )

        check(

            prefix + "Incomplete candle ignored",

            True

        )

        del incomplete

        # ----------------------------------------------------
        # Run 4 — Eight extreme future candles
        # ----------------------------------------------------

        future_result = engine.analyze(

            future_history,

            decision

        )

        total_runs += 1

        compare_values(

            reference,

            extract_outputs(future_result),

            prefix + "Future-data isolation"

        )

        check(

            prefix + "Future candles ignored",

            True

        )

        del future_result

        # ----------------------------------------------------
        # Verify original history was not modified
        # ----------------------------------------------------

        pd.testing.assert_frame_equal(

            history,

            original_history,

            check_exact=True

        )

        check(

            prefix + "Original input unchanged",

            True

        )

        print(

            f"{direction} | "
            f"4/4 inference runs consistent | "
            f"Candidates: "
            f"{reference['candidate_count']}"

        )

    # --------------------------------------------------------
    # C. Model fingerprint after inference
    # --------------------------------------------------------

    after = model_fingerprints()

    check(

        "Artifact inventory unchanged",

        before.keys() == after.keys()

    )

    check(

        "Saved model artifact hashes unchanged",

        before == after

    )

    check(

        "Both original opportunities preserved",

        opportunities == 2

    )

    check(

        "All eight inference runs completed",

        total_runs == 8

    )

    # ========================================================
    # 07. COMPACT FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 65)

    print("FINAL SUMMARY")

    print("=" * 65)

    print(
        f"Validation checks: {len(checks)}/35"
    )

    print(
        "Saved artifacts fingerprinted:",
        len(before)
    )

    print(
        "Saved artifact hashes unchanged:",
        len(before)
    )

    print("Original ML models: 3")

    print("Original GRU/LSTM models: 10")

    print("Behavioural GRU models expected: 3")

    print("Inference runs:", total_runs)

    print("Repeated inference consistency: PASSED")

    print("Incomplete candle isolation: PASSED")

    print("Future candle isolation: PASSED")

    print("Original opportunities:", opportunities)

    print("Original input modification: NO")

    print("Additional NO_TRADE filters: NO")

    print("Direction override: NO")

    print("New training requested: NO")

    print("Protected evaluation datasets supplied: NO")

    print("Automatic trading: NO")

    print("Profitability verified: NO")

    print("Production ready: NO")

    print(
        "Runtime:",
        round(time.perf_counter() - START, 2),
        "seconds"
    )

    print("ENGINE INTEGRITY AUDIT: PASSED")

    print("=" * 65)


if __name__ == "__main__":

    main()