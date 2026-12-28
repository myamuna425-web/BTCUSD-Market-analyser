# ============================================================
# STEP 9I.2 — PRACTICAL COMBINED ML + DL INFERENCE
# ============================================================

from pathlib import Path
import hashlib
import json
import math
import time

import pandas as pd
import numpy as np

from practical_market_data import (
    validate_history
)

from final_combined_engine import (
    FinalCombinedEngine,
    validate_final_output
)

from combined_engine_integrity import (
    model_fingerprints
)


ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "Practical_Market_Test"

SNAPSHOT_STAMP = "20261207_090000_UTC"

EXPECTED_HASH = (
    "4d44af0cf16714e1d750683703b2a6d6d9"
    "f9bb64791853f6d263351931971f71"
)

EXPECTED_DECISION = pd.Timestamp(
    "2026-12-07 09:00:00",
    tz="UTC"
)

EXPECTED_CLOSE = 48541.5

START = time.perf_counter()


# ============================================================
# 01. VALIDATION HELPERS
# ============================================================

def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# ============================================================
# 02. LOAD VERIFIED MARKET SNAPSHOT
# ============================================================

def load_snapshot():

    csv_path = DATA_DIR / (
        f"BTCUSD_15M_{SNAPSHOT_STAMP}.csv"
    )

    metadata_path = DATA_DIR / (
        f"BTCUSD_Metadata_{SNAPSHOT_STAMP}.json"
    )

    require(
        csv_path.is_file(),
        f"Snapshot missing: {csv_path}"
    )

    require(
        metadata_path.is_file(),
        f"Metadata missing: {metadata_path}"
    )

    metadata = json.loads(

        metadata_path.read_text(
            encoding="utf-8"
        )

    )

    fingerprint = file_hash(csv_path)

    require(
        fingerprint == EXPECTED_HASH,
        "Original snapshot fingerprint mismatch"
    )

    require(
        fingerprint == metadata["sha256"],
        "Metadata fingerprint mismatch"
    )

    require(
        metadata["symbol"] == "BTCUSD",
        "Incorrect market symbol"
    )

    require(
        metadata["exchange"] == "Delta Exchange India",
        "Incorrect exchange"
    )

    require(
        metadata["price_type"] == "TRADED",
        "Incorrect price type"
    )

    require(
        metadata["resolution"] == "15m",
        "Incorrect resolution"
    )

    require(
        metadata["rows"] == 4096,
        "Incorrect snapshot row count"
    )

    require(
        metadata["completed_candles_only"] is True,
        "Completed candle contract violated"
    )

    decision = pd.Timestamp(
        metadata["decision_time"]
    )

    require(
        decision == EXPECTED_DECISION,
        "Original decision timestamp mismatch"
    )

    history = pd.read_csv(csv_path)

    history["time"] = pd.to_datetime(

        history["time"],

        utc=True,

        errors="raise"

    )

    for column in [
        "open",
        "high",
        "low",
        "close",
        "volume"
    ]:

        history[column] = pd.to_numeric(

            history[column],

            errors="raise"

        )

    validation = validate_history(
        history,
        decision
    )

    require(
        validation["checks"] == 23,
        "Market data validation incomplete"
    )

    require(
        math.isclose(

            float(history.iloc[-1]["close"]),

            EXPECTED_CLOSE,

            abs_tol=1e-8,

            rel_tol=0

        ),

        "Original market close mismatch"
    )

    return {

        "history": history,

        "decision": decision,

        "metadata": metadata,

        "csv_path": csv_path,

        "metadata_path": metadata_path,

        "fingerprint": fingerprint,

        "validation": validation

    }


# ============================================================
# 03. VERIFY COMBINED INFERENCE
# ============================================================

def audit_inference(result):

    checks = []

    def check(name, condition):

        require(
            bool(condition),
            f"FAIL: {name}"
        )

        checks.append(name)

    final = result["final_analysis"]

    original = result["original_analysis"]

    direction = final["decision"]

    check(

        "Analysis successfully completed",

        direction in (
            "BUY",
            "SELL",
            "NO_TRADE"
        )

    )

    check(

        "Final output contract",

        validate_final_output(final)

    )

    combined = original["combined_analysis"]

    check(

        "Combined analysis available",

        combined is not None

    )

    ml = combined["ml_analysis"]

    strategy = combined["strategy_analysis"]

    dl = combined["original_dl_analysis"]

    optimization = combined["trade_optimization"]

    check(

        "Original three ML models",

        set(ml["predictions"]) == {

            "Frozen25",

            "Lag140",

            "LagMomentum146"

        }

    )

    check(

        "Original ten DL models",

        dl["model_count"] == 10

    )

    check(

        "Original DL sequence shape",

        tuple(dl["sequence_shape"]) in {

            (64, 62),

            (1, 64, 62)

        }

    )

    check(

        "Original strategy evaluation completed",

        strategy["evaluation_completed"]

    )

    check(

        "Original strategy authority",

        direction == strategy["direction"]

    )

    check(

        "No additional NO_TRADE filter",

        not final["additional_no_trade_filter"]

    )

    check(

        "No DL direction override",

        not final["dl_direction_override"]

    )

    check(

        "Automatic trading disabled",

        not final["automatic_trading"]

    )

    check(

        "Production authorization disabled",

        not final["production_ready"]

        and not final["trade_authorized"]

    )

    check(

        "Original decision timestamp",

        pd.Timestamp(final["decision_time"])

        == EXPECTED_DECISION

    )

    # --------------------------------------------------------
    # ACTIVE OPPORTUNITY
    # --------------------------------------------------------

    if direction in ("BUY", "SELL"):

        setup = final["trade_setup"]

        selected = optimization["selected"]

        check(

            "Original opportunity preserved",

            final["original_opportunity"]

        )

        check(

            "Candidate selection completed",

            optimization["status"]
            == "DIAGNOSTIC_COMPLETE"

            and selected is not None

        )

        check(

            "Behavioural sequence shape",

            tuple(
                optimization["sequence_shape"]
            ) in {

                (64, 38),

                (1, 64, 38)

            }

        )

        check(

            "Candidate population available",

            optimization["candidate_count"] > 1

        )

        check(

            "Selected direction preserved",

            selected["Original_Direction"]
            == direction

        )

        check(

            "Selected strategy preserved",

            selected["Strategy"]
            == setup["strategy"]

        )

        check(

            "Original risk cap preserved",

            setup["risk_points"]

            <=

            setup["original_risk_points"] + 1e-8

        )

        check(

            "Cover integration completed",

            final["cover_integration_completed"]

        )

        check(

            "Initial stop remains effective",

            setup["cover"]["effective_stop"]

            == setup["stop_loss"]

        )

        check(

            "No premature cover activation",

            not setup["cover"]["cover_activated"]

        )

    # --------------------------------------------------------
    # ORIGINAL NO_TRADE
    # --------------------------------------------------------

    else:

        check(

            "Original NO_TRADE preserved",

            not final["original_opportunity"]

        )

        check(

            "No artificial trade setup",

            final["trade_setup"] is None

        )

        check(

            "No forced candidate selection",

            optimization["selected"] is None

            and optimization["candidate_count"] == 0

        )

    # --------------------------------------------------------
    # FINAL SERIALIZATION
    # --------------------------------------------------------

    json.dumps(
        final,
        allow_nan=False
    )

    check(
        "Strict JSON serialization",
        True
    )

    return checks


# ============================================================
# 04. PRINT COMPACT MARKET ANALYSIS
# ============================================================

def print_analysis(result):

    final = result["final_analysis"]

    combined = result[
        "original_analysis"
    ][
        "combined_analysis"
    ]

    ml = combined["ml_analysis"]

    strategy = combined["strategy_analysis"]

    optimization = combined["trade_optimization"]

    print("\n" + "=" * 65)

    print("ML MODEL ANALYSIS")

    print("=" * 65)

    for name, prediction in ml["predictions"].items():

        print(

            f"{name}: "

            f"{prediction['predicted_class']} | "

            f"Confidence: "

            f"{prediction['confidence_percent']:.2f}%"

        )

    print("\n" + "=" * 65)

    print("ORIGINAL STRATEGY ANALYSIS")

    print("=" * 65)

    print(
        "ML direction:",
        final["ml_direction"]
    )

    print(
        "Strategy direction:",
        final["strategy_direction"]
    )

    print(
        "Relationship:",
        final["relationship"]
    )

    print(
        "Selected strategy:",
        strategy.get("selected_strategy")
    )

    print(
        "Original opportunity:",
        final["original_opportunity"]
    )

    print(
        "Strategy reason:",
        strategy.get("reason")
    )

    print("\n" + "=" * 65)

    print("FINAL CONSOLIDATED ANALYSIS")

    print("=" * 65)

    print("Symbol: BTCUSD")

    print(
        "Decision time:",
        final["decision_time"]
    )

    print(
        "Snapshot close:",
        EXPECTED_CLOSE
    )

    print(
        "Final decision:",
        final["decision"]
    )

    confidence = final.get("confidence")

    if confidence is not None:

        print(

            "Confidence:",

            round(confidence["score"], 2),

            "%"

        )

    print(
        "Reason:",
        final.get("reason")
    )

    setup = final["trade_setup"]

    if setup is None:

        print("Trade setup: NONE")

        print("Candidates: 0")

        print(
            "Behavioural GRU scoring: "
            "NOT REQUIRED"
        )

        return

    cover = setup["cover"]

    print(
        "Strategy:",
        setup["strategy"]
    )

    print(
        "Entry:",
        round(setup["entry"], 2)
    )

    print(
        "Stop loss:",
        round(setup["stop_loss"], 2)
    )

    print(
        "Target:",
        round(setup["target"], 2)
    )

    print(
        "Risk points:",
        round(setup["risk_points"], 2)
    )

    print(
        "Reward points:",
        round(setup["reward_points"], 2)
    )

    print(
        "Gross risk-reward:",
        round(setup["gross_risk_reward"], 4)
    )

    print(
        "Original risk:",
        round(setup["original_risk_points"], 2)
    )

    print(
        "Reward 300+ points:",
        setup["reward_300_plus"]
    )

    print(
        "Cover status:",
        cover["status"]
    )

    print(
        "Cover trigger:",
        cover["trigger_price"]
    )

    print(
        "Protective stop:",
        cover["protected_stop"]
    )

    print(
        "Cover estimated only:",
        cover["estimated_only"]
    )

    print(
        "Invalidation:",
        setup["invalidation"]
    )

    print(
        "Entry method:",
        setup["entry_method"]
    )

    print(
        "Stop method:",
        setup["stop_method"]
    )

    print(
        "Target method:",
        setup["target_method"]
    )

    print(
        "Entry expiry:",
        setup["entry_expiry"]
    )

    print(
        "Common execution deadline:",
        setup["common_execution_deadline"]
    )

    print(

        "Predicted execution probability:",

        round(
            setup["predicted_execution_probability"]
            * 100,
            2
        ),

        "%"

    )

    print(

        "Predicted net points:",

        round(setup["predicted_net_points"], 4)

    )

    print(

        "Statistical score:",

        round(setup["statistical_score"], 4)

    )

    print(

        "GRU-assisted score:",

        round(setup["gru_assisted_score"], 4)

    )

    print(

        "Candidates:",

        optimization["candidate_count"]

    )


# ============================================================
# 05. SAVE INDEPENDENT DIAGNOSTIC RESULT
# ============================================================

def save_result(result, snapshot):

    final = result["final_analysis"]

    output = {

        "purpose": "PRACTICAL_DIAGNOSTIC",

        "snapshot_sha256":
            snapshot["fingerprint"],

        "snapshot_file":
            snapshot["csv_path"].name,

        "snapshot_close":
            EXPECTED_CLOSE,

        "final_analysis":
            final,

        "profitability_verified":
            False,

        "trade_authorized":
            False

    }

    path = DATA_DIR / (

        f"BTCUSD_Combined_Analysis_"

        f"{SNAPSHOT_STAMP}.json"

    )

    content = json.dumps(

        output,

        indent=2,

        allow_nan=False

    )

    # Preserve every existing diagnostic result.

    if path.exists():

        existing = json.loads(

            path.read_text(
                encoding="utf-8"
            )

        )

        require(

            existing == output,

            "Existing analysis differs; "
            "original result retained"

        )

    else:

        path.write_text(

            content,

            encoding="utf-8"

        )

    return path


# ============================================================
# 06. MAIN PRACTICAL INFERENCE
# ============================================================

def main():

    print("=" * 65)

    print("STEP 9I.2 - PRACTICAL COMBINED INFERENCE")

    print("=" * 65)

    snapshot = load_snapshot()

    history = snapshot["history"]

    decision = snapshot["decision"]

    history_before = history.copy(
        deep=True
    )

    print("Snapshot SHA256: VERIFIED")

    print("Market data validation: 23/23")

    print("Actual candles:", len(history))

    before = model_fingerprints()

    source_files = [

        ROOT / "consolidated_decision.py",

        ROOT / "final_combined_engine.py",

        ROOT / "original_cover_execution.py",

        ROOT / "Original_Cell16C_Source.txt",

        ROOT / "btcusd_five_strategy_rules.py",

        ROOT / "btcusd_strategy_engine.py",

        snapshot["csv_path"],

        snapshot["metadata_path"]

    ]

    source_before = {

        path: file_hash(path)

        for path in source_files

    }

    engine = FinalCombinedEngine(

        ROOT,

        trusted_local_models=True

    )

    result = engine.analyze(

        history,

        decision

    )

    final = result["final_analysis"]

    if final["decision"] == "ANALYSIS_UNAVAILABLE":

        print("\nFINAL SUMMARY")

        print("Decision: ANALYSIS_UNAVAILABLE")

        print("Reason:", final.get("reason"))

        print("Error type:", final.get("error_type"))

        print("PRACTICAL INFERENCE: FAILED")

        return

    checks = audit_inference(result)

    after = model_fingerprints()

    require(

        before == after,

        "Saved model artifact integrity violated"

    )

    checks.append("Model artifacts unchanged")

    source_after = {

        path: file_hash(path)

        for path in source_files

    }

    require(

        source_before == source_after,

        "Original source or snapshot modified"

    )

    checks.append("Original source unchanged")

    pd.testing.assert_frame_equal(

        history,

        history_before,

        check_exact=True

    )

    checks.append("Original input unchanged")

    output_path = save_result(
        result,
        snapshot
    )

    print_analysis(result)

    # ========================================================
    # 07. FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 65)

    print("FINAL SUMMARY")

    print("=" * 65)

    expected_checks = (

        27

        if final["decision"] in ("BUY", "SELL")

        else 20

    )

    require(

        len(checks) == expected_checks,

        "Unexpected validation count"

    )

    print(

        f"Validation checks: "

        f"{len(checks)}/{expected_checks}"

    )

    print("Snapshot integrity: VERIFIED")

    print("Market data validation: 23/23")

    print("Actual 15M candles: 4096")

    print("Original ML models: 3")

    print("Original GRU/LSTM models: 10")

    print("Behavioural GRU models configured: 3")

    print("Original strategies configured: 5")

    print(

        "Saved artifacts unchanged:",

        f"{len(after)}/{len(before)}"

    )

    print("ML direction:", final["ml_direction"])

    print(
        "Strategy direction:",
        final["strategy_direction"]
    )

    print("Final decision:", final["decision"])

    print(
        "Original opportunity:",
        final["original_opportunity"]
    )

    print("Original strategy authority: PRESERVED")

    print("Additional NO_TRADE filters: NO")

    print("Direction override: NO")

    print("New training requested: NO")

    print("Automatic trading: NO")

    print("Profitability verified: NO")

    print("Production ready: NO")

    print("Saved result:", output_path.name)

    print(

        "Runtime:",

        round(time.perf_counter() - START, 2),

        "seconds"

    )

    print("PRACTICAL COMBINED INFERENCE: PASSED")

    print("=" * 65)


if __name__ == "__main__":

    main()