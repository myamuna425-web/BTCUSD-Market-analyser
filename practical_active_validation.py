# ============================================================
# STEP 9I.2B — ACTUAL BUY AND SELL VALIDATION
# ============================================================

from pathlib import Path
from contextlib import redirect_stdout
from copy import deepcopy

import hashlib
import io
import json
import math
import time

import numpy as np
import pandas as pd

from practical_market_data import (
    fetch_history,
    validate_history,
    save_snapshot
)

from practical_combined_inference import load_snapshot

from strategy_adapter import analyze_original_strategies

from final_combined_engine import (
    FinalCombinedEngine,
    validate_final_output
)

from combined_engine_integrity import (
    model_fingerprints,
    compare_values
)


ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "Practical_Market_Test"

SCAN_HOURS = 72

HISTORY_BARS = 4096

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
# 02. FIND ACTUAL STRATEGY OPPORTUNITIES
# ============================================================

def discover_opportunities(snapshot):

    history = snapshot["history"]

    anchor = snapshot["decision"]

    found = {}

    scanned = 0

    counts = {
        "BUY": 0,
        "SELL": 0,
        "NO_TRADE": 0
    }

    for hours_back in range(
        1, SCAN_HOURS + 1
    ):

        decision = anchor - pd.Timedelta(
            hours=hours_back
        )

        completed = history.loc[

            history["time"]
            + pd.Timedelta(minutes=15)
            <= decision

        ].copy().reset_index(drop=True)

        result = analyze_original_strategies(

            completed,

            decision

        )

        require(

            result["evaluation_completed"],

            f"Strategy evaluation failed at "
            f"{decision}: {result['reason']}"

        )

        direction = result["direction"]

        require(
            direction in counts,
            "Unexpected strategy direction"
        )

        counts[direction] += 1

        scanned += 1

        if direction in ("BUY", "SELL"):

            if direction not in found:

                found[direction] = {

                    "decision": decision,

                    "strategy":
                        result["selected_strategy"],

                    "original_result":
                        result["original_result"]

                }

        if len(found) == 2:

            break

    print("Hourly boundaries scanned:", scanned)

    print("BUY opportunities observed:", counts["BUY"])

    print("SELL opportunities observed:", counts["SELL"])

    print("NO_TRADE observations:", counts["NO_TRADE"])

    for direction, case in found.items():

        print(

            f"{direction} case identified | "

            f"{case['decision']} | "

            f"{case['strategy']}"

        )

    return found, scanned, counts


# ============================================================
# 03. PREPARE EXACT MARKET HISTORY
# ============================================================

def prepare_case(direction, case, anchor_snapshot):

    decision = case["decision"]

    with redirect_stdout(io.StringIO()):

        history, fetched_decision = fetch_history(
            decision
        )

    require(
        fetched_decision == decision,
        "Fetched decision timestamp mismatch"
    )

    validation = validate_history(

        history,

        decision

    )

    require(
        validation["checks"] == 23,
        "Market data validation incomplete"
    )

    # Verify overlapping exchange candles against
    # the previously verified market snapshot.

    anchor_history = anchor_snapshot["history"]

    overlap = history.merge(

        anchor_history,

        on="time",

        suffixes=("_new", "_original"),

        validate="one_to_one"

    )

    require(
        len(overlap) > 0,
        "No overlapping candles for verification"
    )

    for column in [

        "open",
        "high",
        "low",
        "close",
        "volume"

    ]:

        require(

            np.allclose(

                overlap[f"{column}_new"],

                overlap[f"{column}_original"],

                atol=1e-8,

                rtol=0

            ),

            f"Overlapping {column} values changed"

        )

    # Re-evaluate using the full 4096-candle window.
    # Discovery history was shorter than this window.

    strategy = analyze_original_strategies(

        history,

        decision

    )

    require(

        strategy["evaluation_completed"],

        f"Full-window strategy evaluation failed: "
        f"{strategy['reason']}"

    )

    require(

        strategy["direction"] == direction,

        "Full-window direction differs from discovery"

    )

    require(

        strategy["selected_strategy"]
        == case["strategy"],

        "Full-window strategy differs from discovery"

    )

    path, fingerprint = save_snapshot(

        history,

        decision

    )

    return {

        "history": history,

        "decision": decision,

        "strategy": strategy,

        "snapshot_path": path,

        "snapshot_hash": fingerprint,

        "overlap_rows": len(overlap)

    }


# ============================================================
# 04. ACTIVE TRADE VALIDATION
# ============================================================

def validate_active_result(
    result,
    direction,
    case
):

    checks = []

    def check(name, condition):

        require(

            bool(condition),

            f"{direction} | FAIL: {name}"

        )

        checks.append(name)

    final = result["final_analysis"]

    check(

        "Analysis completed",

        final["decision"] != "ANALYSIS_UNAVAILABLE"

    )

    check(

        "Expected direction",

        final["decision"] == direction

    )

    check(

        "Final output contract",

        validate_final_output(final)

    )

    combined = result[
        "original_analysis"
    ][
        "combined_analysis"
    ]

    strategy = combined["strategy_analysis"]

    optimization = combined["trade_optimization"]

    setup = final["trade_setup"]

    selected = optimization["selected"]

    check(

        "Original strategy authority",

        final["strategy_direction"] == direction

    )

    check(

        "Original opportunity preserved",

        final["original_opportunity"]

    )

    check(

        "Original strategy preserved",

        setup["strategy"]
        == case["strategy"]["selected_strategy"]

    )

    compare_values(

        strategy["original_result"],

        case["strategy"]["original_result"]

    )

    check(
        "Original strategy output preserved",
        True
    )

    check(

        "Three ML predictions",

        set(
            combined["ml_analysis"]["predictions"]
        ) == {

            "Frozen25",
            "Lag140",
            "LagMomentum146"

        }

    )

    check(

        "Ten original DL models",

        combined["original_dl_analysis"][
            "model_count"
        ] == 10

    )

    check(

        "Original DL sequence",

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

        "Behavioural sequence",

        tuple(

            optimization["sequence_shape"]

        ) in {

            (64, 38),

            (1, 64, 38)

        }

    )

    check(

        "Candidate scoring completed",

        optimization["status"]
        == "DIAGNOSTIC_COMPLETE"

    )

    check(

        "Candidate population available",

        optimization["candidate_count"] > 1

    )

    check(

        "Selected candidate available",

        selected is not None

    )

    check(

        "Selected candidate identity",

        selected["Candidate_ID"]
        == setup["candidate_id"]

    )

    check(

        "Entry preserved",

        setup["entry"]
        == selected["Candidate_Entry"]

    )

    check(

        "Stop preserved",

        setup["stop_loss"]
        == selected["Candidate_Stop"]

    )

    check(

        "Target preserved",

        setup["target"]
        == selected["Candidate_Target"]

    )

    check(

        "Original risk cap",

        setup["risk_points"]
        <= setup["original_risk_points"] + 1e-8

    )

    check(

        "Cover integration completed",

        final["cover_integration_completed"]

    )

    check(

        "Initial stop preserved",

        setup["cover"]["effective_stop"]
        == setup["stop_loss"]

    )

    check(

        "No premature cover activation",

        not setup["cover"]["cover_activated"]

    )

    check(

        "No additional filters",

        not final["additional_no_trade_filter"]

    )

    check(

        "No direction override",

        not final["dl_direction_override"]

    )

    check(

        "Decision timestamp preserved",

        pd.Timestamp(final["decision_time"])
        == case["decision"]

    )

    check(

        "No training or trading authorization",

        not final["new_training"]

        and not final["automatic_trading"]

        and not final["trade_authorized"]

        and not final["production_ready"]

    )

    json.dumps(final, allow_nan=False)

    check(
        "JSON serialization",
        True
    )

    return checks


# ============================================================
# 05. SAVE AND DISPLAY ACTIVE ANALYSIS
# ============================================================

def save_analysis(result, case):

    final = result["final_analysis"]

    stamp = case["decision"].strftime(
        "%Y%m%d_%H%M%S_UTC"
    )

    path = DATA_DIR / (

        f"BTCUSD_Active_Validation_"

        f"{final['decision']}_{stamp}.json"

    )

    output = {

        "purpose": "ACTIVE_FUNCTIONALITY_TEST",

        "snapshot_file":
            case["snapshot_path"].name,

        "snapshot_sha256":
            case["snapshot_hash"],

        "snapshot_close":
            float(case["history"].iloc[-1]["close"]),

        "final_analysis": final,

        "future_outcomes_evaluated": False,

        "profitability_verified": False,

        "trade_authorized": False

    }

    if path.exists():

        existing = json.loads(
            path.read_text(encoding="utf-8")
        )

        compare_values(existing, output)

    else:

        path.write_text(

            json.dumps(

                output,

                indent=2,

                allow_nan=False

            ),

            encoding="utf-8"

        )

    return path


def print_case(result, case, checks):

    final = result["final_analysis"]

    setup = final["trade_setup"]

    cover = setup["cover"]

    combined = result[
        "original_analysis"
    ][
        "combined_analysis"
    ]

    print("\n" + "=" * 65)

    print(
        f"ACTUAL {final['decision']} ANALYSIS"
    )

    print("=" * 65)

    print(
        "Validation:",
        f"{len(checks)}/27"
    )

    print(
        "Decision time IST:",
        case["decision"].tz_convert(
            "Asia/Kolkata"
        )
    )

    print(
        "Market close:",
        case["history"].iloc[-1]["close"]
    )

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
        "Original risk:",
        round(setup["original_risk_points"], 2)
    )

    print(
        "Optimized risk:",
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
        "Protected stop:",
        cover["protected_stop"]
    )

    print(
        "Invalidation:",
        setup["invalidation"]
    )

    print(
        "Confidence:",
        round(final["confidence"]["score"], 2)
    )

    print(

        "Predicted fill probability:",

        round(
            setup["predicted_execution_probability"]
            * 100,
            2
        )

    )

    print(

        "Predicted net points:",

        round(
            setup["predicted_net_points"],
            4
        )

    )

    print(

        "Candidates:",

        combined["trade_optimization"][
            "candidate_count"
        ]

    )

    print(
        "Overlapping candles verified:",
        case["overlap_rows"]
    )


# ============================================================
# 06. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 65)

    print("STEP 9I.2B - ACTUAL BUY AND SELL VALIDATION")

    print("=" * 65)

    anchor = load_snapshot()

    anchor_hash = file_hash(
        anchor["csv_path"]
    )

    before = model_fingerprints()

    require(
        len(before) > 0,
        "No model artifacts fingerprinted"
    )

    protected_sources = [

        ROOT / "strategy_adapter.py",

        ROOT / "btcusd_strategy_engine.py",

        ROOT / "btcusd_five_strategy_rules.py",

        ROOT / "consolidated_decision.py",

        ROOT / "final_combined_engine.py",

        ROOT / "original_cover_execution.py",

        ROOT / "Original_Cell16C_Source.txt"

    ]

    source_before = {

        path: file_hash(path)

        for path in protected_sources

    }

    found, scanned, counts = discover_opportunities(
        anchor
    )

    if not found:

        print("\nFINAL SUMMARY")

        print("Active opportunities found: 0")

        print("Validation status: INCOMPLETE")

        print("No forced trades: YES")

        return

    with redirect_stdout(io.StringIO()):

        engine = FinalCombinedEngine(

            ROOT,

            trusted_local_models=True

        )

    completed = []

    total_checks = 0

    total_candidates = 0

    for direction in ("BUY", "SELL"):

        if direction not in found:

            print(
                f"{direction}: "
                "No eligible case in scan window"
            )

            continue

        case = prepare_case(

            direction,

            found[direction],

            anchor

        )

        history_before = case["history"].copy(
            deep=True
        )

        result = engine.analyze(

            case["history"],

            case["decision"]

        )

        final = result["final_analysis"]

        require(

            final["decision"]
            != "ANALYSIS_UNAVAILABLE",

            f"{direction}: {final.get('reason')}"

        )

        checks = validate_active_result(

            result,

            direction,

            case

        )

        require(
            len(checks) == 27,
            "Unexpected validation count"
        )

        pd.testing.assert_frame_equal(

            case["history"],

            history_before,

            check_exact=True

        )

        require(

            file_hash(case["snapshot_path"])
            == case["snapshot_hash"],

            "Market snapshot modified"

        )

        output_path = save_analysis(
            result,
            case
        )

        print_case(
            result,
            case,
            checks
        )

        print(
            "Saved analysis:",
            output_path.name
        )

        total_checks += len(checks)

        total_candidates += result[
            "original_analysis"
        ][
            "combined_analysis"
        ][
            "trade_optimization"
        ][
            "candidate_count"
        ]

        completed.append(direction)

    # --------------------------------------------------------
    # GLOBAL INTEGRITY
    # --------------------------------------------------------

    after = model_fingerprints()

    require(

        before == after,

        "Model artifact integrity failed"

    )

    total_checks += 1

    require(

        source_before == {

            path: file_hash(path)

            for path in protected_sources

        },

        "Original source integrity failed"

    )

    total_checks += 1

    require(

        file_hash(anchor["csv_path"])
        == anchor_hash,

        "Anchor snapshot modified"

    )

    total_checks += 1

    expected_checks = (
        len(completed) * 27 + 3
    )

    require(

        total_checks == expected_checks,

        "Unexpected final validation count"

    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 65)

    print("FINAL SUMMARY")

    print("=" * 65)

    print(

        "Validation checks:",

        f"{total_checks}/{expected_checks}"

    )

    print("Hourly boundaries scanned:", scanned)

    print(

        "Actual BUY:",

        "PASSED" if "BUY" in completed
        else "NOT FOUND"

    )

    print(

        "Actual SELL:",

        "PASSED" if "SELL" in completed
        else "NOT FOUND"

    )

    print("Actual NO_TRADE: PREVIOUSLY PASSED")

    print(

        "Active opportunities preserved:",

        f"{len(completed)}/{len(found)}"

    )

    print("Total candidates:", total_candidates)

    print(

        "Saved artifacts unchanged:",

        f"{len(after)}/{len(before)}"

    )

    print("Original strategy rules: PRESERVED")

    print("Original source integrity: VERIFIED")

    print("Future outcomes evaluated: NO")

    print("Additional NO_TRADE filters: NO")

    print("Direction override: NO")

    print("New training: NO")

    print("Automatic trading: NO")

    print("Profitability verified: NO")

    print("Production ready: NO")

    print(

        "Runtime:",

        round(time.perf_counter() - START, 2),

        "seconds"

    )

    if len(completed) == 2:

        print("ACTUAL ACTIVE VALIDATION: PASSED")

    else:

        print("ACTUAL ACTIVE VALIDATION: INCOMPLETE")

    print("=" * 65)


if __name__ == "__main__":

    main()