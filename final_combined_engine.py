# ============================================================
# STEP 9H.6D — FINAL COMBINED ENGINE INTEGRATION
# ============================================================

from pathlib import Path
from copy import deepcopy
import hashlib
import json
import math
import time

import numpy as np
import pandas as pd

from consolidated_decision import (
    ConsolidatedDecisionEngine
)

from combined_original_dl import (
    corrected_history
)

from original_cover_execution import (
    build_cover_plan,
    protective_price
)

from combined_engine_integrity import (
    model_fingerprints,
    compare_values
)


ROOT = Path(__file__).resolve().parent

ATOL = 1e-8

START = time.perf_counter()


# ============================================================
# 01. VALIDATION HELPERS
# ============================================================

def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def json_safe(value):

    if isinstance(value, dict):

        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [json_safe(v) for v in value]

    if isinstance(value, np.ndarray):

        return json_safe(value.tolist())

    if isinstance(value, np.generic):

        return json_safe(value.item())

    if isinstance(value, pd.Timestamp):

        return value.isoformat()

    if isinstance(value, float):

        require(
            math.isfinite(value),
            "Non-finite final output"
        )

    return value


# ============================================================
# 02. FINAL COVER INTEGRATION
# ============================================================

def integrate_cover(result):

    final = deepcopy(
        result["consolidated_decision"]
    )

    direction = final["decision"]

    final["cover_integration_completed"] = False

    final["automatic_trading"] = False

    final["production_ready"] = False

    final["profitability_verified"] = False

    final["trade_authorized"] = False

    # Preserve original NO_TRADE and unavailable states.

    if direction not in ("BUY", "SELL"):

        require(
            final["trade_setup"] is None,
            "Inactive decision contains trade setup"
        )

        return final

    combined = result["combined_analysis"]

    optimization = combined["trade_optimization"]

    selected = optimization["selected"]

    require(
        selected is not None,
        "Selected candidate missing"
    )

    setup = final["trade_setup"]

    require(
        setup is not None,
        "Active trade setup missing"
    )

    require(
        selected["Original_Direction"] == direction,
        "Selected direction mismatch"
    )

    require(
        selected["Candidate_ID"]
        == setup["candidate_id"],
        "Selected candidate identity mismatch"
    )

    # Use the selected planned entry.
    # No actual fill has occurred.

    plan = build_cover_plan(selected)

    previous_cover = deepcopy(
        setup["cover"]
    )

    setup["cover"] = {

        **previous_cover,

        "enabled":
            plan["Cover_Enabled"],

        "method":
            plan["Cover_Method"],

        "trigger_price":
            plan["Cover_Trigger"],

        "protected_stop":
            plan["Protective_Stop"],

        "effective_stop":
            plan["Effective_Stop"],

        "activation_points":
            plan["Cover_Activation_Points"],

        "lock_points":
            plan["Cover_Lock_Points"],

        "cost_adjusted_be":
            plan["Cover_Cost_Adjusted_BE"],

        "execution_cost_rate":
            plan["Cover_Execution_Cost_Rate"],

        "reference_fill_price":
            plan["Reference_Fill_Price"],

        "actual_fill_available":
            plan["Actual_Fill_Available"],

        "estimated_only":
            plan["Estimated_Only"],

        "protection_valid":
            plan["Protection_Valid"],

        "protection_fallback":
            plan["Protection_Fallback"],

        "cover_activated":
            plan["Cover_Activated"],

        "requires_completed_candle":
            plan["Requires_Completed_Candle"],

        "effective_from_next_bar":
            plan["Effective_From_Next_Bar"],

        "exact_cost_adjusted_stop_pending":
            False,

        "actual_fill_recalculation_required":
            bool(plan["Cover_Enabled"]),

        "status":
            plan["Status"]
    }

    final["cover_integration_completed"] = True

    return final


# ============================================================
# 03. FINAL OUTPUT VALIDATION
# ============================================================

def validate_final_output(final):

    direction = final["decision"]

    require(
        direction in {

            "BUY",
            "SELL",
            "NO_TRADE",
            "ANALYSIS_UNAVAILABLE"

        },
        "Invalid consolidated decision"
    )

    require(
        not final["trade_authorized"],
        "Unexpected trading authorization"
    )

    require(
        not final["production_ready"],
        "Unexpected production authorization"
    )

    require(
        not final["automatic_trading"],
        "Automatic trading must remain disabled"
    )

    if direction not in ("BUY", "SELL"):

        require(
            final["trade_setup"] is None,
            "Inactive decision has trade setup"
        )

        return True

    require(
        final["strategy_direction"] == direction,
        "Original strategy authority violated"
    )

    require(
        final["original_opportunity"],
        "Original opportunity lost"
    )

    require(
        not final["additional_no_trade_filter"],
        "Additional NO_TRADE filter detected"
    )

    require(
        not final["dl_direction_override"],
        "DL direction override detected"
    )

    setup = final["trade_setup"]

    entry = float(setup["entry"])

    stop = float(setup["stop_loss"])

    target = float(setup["target"])

    sign = 1 if direction == "BUY" else -1

    require(
        np.isfinite([entry, stop, target]).all(),
        "Non-finite trade geometry"
    )

    require(
        min(entry, stop, target) > 0,
        "Invalid trade prices"
    )

    risk = sign * (entry - stop)

    reward = sign * (target - entry)

    require(
        risk > 0 and reward > 0,
        "Invalid trade geometry"
    )

    require(
        risk <= setup["original_risk_points"] + ATOL,
        "Original risk cap exceeded"
    )

    require(
        math.isclose(
            risk,
            setup["risk_points"],
            abs_tol=ATOL,
            rel_tol=0
        ),
        "Risk calculation mismatch"
    )

    require(
        math.isclose(
            reward,
            setup["reward_points"],
            abs_tol=ATOL,
            rel_tol=0
        ),
        "Reward calculation mismatch"
    )

    require(
        setup["invalidation"] == stop,
        "Invalidation mismatch"
    )

    confidence = final["confidence"]

    require(
        0 <= float(confidence["score"]) <= 100,
        "Invalid confidence score"
    )

    require(
        not confidence["used_as_trade_filter"],
        "Confidence must not filter opportunities"
    )

    cover = setup["cover"]

    require(
        final["cover_integration_completed"],
        "Cover integration incomplete"
    )

    require(
        cover["effective_stop"] == stop,
        "Initial stop modified before activation"
    )

    require(
        not cover["cover_activated"],
        "Cover activated without market execution"
    )

    require(
        not cover["actual_fill_available"],
        "Unexpected actual fill"
    )

    if cover["protection_valid"]:

        protected = float(
            cover["protected_stop"]
        )

        require(
            sign * (protected - stop) > 0,
            "Protection does not improve stop"
        )

        require(
            sign * (target - protected) > 0,
            "Protection exceeds target"
        )

        expected = protective_price(

            direction,

            entry,

            cover["lock_points"],

            cover["cost_adjusted_be"]

        )

        require(
            math.isclose(
                protected,
                expected,
                abs_tol=ATOL,
                rel_tol=0
            ),
            "Original protective formula mismatch"
        )

        require(
            cover["requires_completed_candle"]
            and cover["effective_from_next_bar"],
            "Original activation rules changed"
        )

    else:

        require(
            cover["protected_stop"] is None,
            "Invalid protection must not be displayed"
        )

    return True


# ============================================================
# 04. FINAL ENGINE
# ============================================================

class FinalCombinedEngine:

    def __init__(
        self,
        root=ROOT,
        trusted_local_models=False
    ):

        self.root = Path(root).resolve()

        self.engine = ConsolidatedDecisionEngine(

            self.root,

            trusted_local_models=trusted_local_models

        )

    def analyze(self, history, decision_time):

        original_result = self.engine.analyze(

            history,

            decision_time

        )

        final = integrate_cover(
            original_result
        )

        validate_final_output(final)

        final = json_safe(final)

        # Confirm strict JSON serialization.

        json.dumps(
            final,
            allow_nan=False
        )

        return {

            "final_analysis": final,

            "original_analysis":
                original_result

        }


# ============================================================
# 05. SYNTHETIC COVER BRANCH VALIDATION
# ============================================================

def test_cover_branches(result):

    original = result["original_analysis"]

    selected = original[
        "combined_analysis"
    ][
        "trade_optimization"
    ][
        "selected"
    ]

    direction = selected["Original_Direction"]

    sign = 1 if direction == "BUY" else -1

    # Independent test candidate.
    # Never replaces the engine-selected candidate.

    candidate = dict(selected)

    candidate.update({

        "Candidate_Entry": 70000.0,

        "Candidate_Stop":
            70000.0 - sign * 400,

        "Candidate_Target":
            70000.0 + sign * 1000,

        "Cover_Enabled": True,

        "Cover_Method": "SYNTHETIC_TEST",

        "Cover_Activation_Points": 300.0,

        "Cover_Lock_Points": 50.0,

        "Cover_Cost_Adjusted_BE": True,

        "Cover_Execution_Cost_Rate": 0.00069

    })

    valid = build_cover_plan(candidate)

    require(
        valid["Protection_Valid"],
        "Valid cover branch failed"
    )

    disabled = build_cover_plan(

        dict(
            candidate,
            Cover_Enabled=False
        )

    )

    require(
        disabled["Status"] == "COVER_DISABLED"
        and disabled["Protective_Stop"] is None,
        "Disabled cover branch failed"
    )

    fallback = build_cover_plan(

        dict(

            candidate,

            Candidate_Target=
                70000.0 + sign * 50,

            Cover_Activation_Points=20.0,

            Cover_Lock_Points=0.0

        )

    )

    require(
        fallback["Protection_Fallback"]
        and not fallback["Additional_NO_TRADE_Gate"],
        "Fallback cover branch failed"
    )

    actual = build_cover_plan(

        candidate,

        fill_price=70000.0 - sign * 20

    )

    require(
        actual["Actual_Fill_Available"]
        and actual["Protection_Valid"],
        "Actual fill recalculation failed"
    )

    return 4


# ============================================================
# 06. COMPLETE ENGINE SELF-TEST
# ============================================================

def self_test():

    print("=" * 65)

    print("STEP 9H.6D - FINAL COMBINED ENGINE")

    print("=" * 65)

    checks = []

    def check(name, condition):

        require(
            bool(condition),
            f"FAIL: {name}"
        )

        checks.append(name)

    before = model_fingerprints()

    source_path = ROOT / "Original_Cell16C_Source.txt"

    source_before = hashlib.sha256(
        source_path.read_bytes()
    ).hexdigest()

    engine = FinalCombinedEngine(

        ROOT,

        trusted_local_models=True

    )

    opportunities = 0

    total_candidates = 0

    cover_branch_tests = 0

    for direction in ("BUY", "SELL"):

        history, decision = corrected_history(
            direction
        )

        history_before = history.copy(
            deep=True
        )

        result = engine.analyze(
            history,
            decision
        )

        final = result["final_analysis"]

        original_result = result[
            "original_analysis"
        ]

        original_final = original_result[
            "consolidated_decision"
        ]

        combined = original_result[
            "combined_analysis"
        ]

        setup = final["trade_setup"]

        original_setup = original_final[
            "trade_setup"
        ]

        prefix = direction + " | "

        check(
            prefix + "Direction preserved",
            final["decision"] == direction
        )

        check(
            prefix + "Original opportunity preserved",
            final["original_opportunity"]
        )

        opportunities += 1

        check(
            prefix + "Strategy authority preserved",
            final["strategy_direction"] == direction
        )

        check(
            prefix + "Candidate identity preserved",
            setup["candidate_id"]
            == original_setup["candidate_id"]
        )

        check(
            prefix + "Entry preserved",
            setup["entry"] == original_setup["entry"]
        )

        check(
            prefix + "SL preserved",
            setup["stop_loss"]
            == original_setup["stop_loss"]
        )

        check(
            prefix + "Target preserved",
            setup["target"]
            == original_setup["target"]
        )

        check(
            prefix + "Invalidation preserved",
            setup["invalidation"]
            == original_setup["invalidation"]
        )

        compare_values(

            final["confidence"],

            original_final["confidence"]

        )

        check(
            prefix + "Confidence preserved",
            True
        )

        # Every existing non-cover setup field
        # must remain unchanged.

        compare_values(

            {
                k: v
                for k, v in setup.items()
                if k != "cover"
            },

            {
                k: v
                for k, v in original_setup.items()
                if k != "cover"
            }

        )

        check(
            prefix + "All non-cover setup fields preserved",
            True
        )

        check(
            prefix + "Risk cap preserved",
            setup["risk_points"]
            <= setup["original_risk_points"] + ATOL
        )

        check(
            prefix + "Cover integration completed",
            final["cover_integration_completed"]
        )

        check(
            prefix + "Initial stop remains effective",
            setup["cover"]["effective_stop"]
            == setup["stop_loss"]
        )

        check(
            prefix + "No premature cover activation",
            not setup["cover"]["cover_activated"]
        )

        check(
            prefix + "No additional filter",
            not final["additional_no_trade_filter"]
        )

        check(
            prefix + "No direction override",
            not final["dl_direction_override"]
        )

        check(
            prefix + "Three original ML models",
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
            prefix + "Production protected",
            not final["trade_authorized"]
            and not final["production_ready"]
        )

        pd.testing.assert_frame_equal(

            history,

            history_before,

            check_exact=True

        )

        check(
            prefix + "Input unchanged",
            True
        )

        json.dumps(
            final,
            allow_nan=False
        )

        check(
            prefix + "JSON serialization",
            True
        )

        cover_branch_tests += test_cover_branches(
            result
        )

        check(
            prefix + "Four cover branches",
            True
        )

        candidate_count = combined[
            "trade_optimization"
        ][
            "candidate_count"
        ]

        total_candidates += candidate_count

        print("\n" + "-" * 65)

        print("Decision:", final["decision"])

        print("Strategy:", setup["strategy"])

        print("Entry:", round(setup["entry"], 2))

        print("Stop loss:", round(setup["stop_loss"], 2))

        print("Target:", round(setup["target"], 2))

        print("Cover status:", setup["cover"]["status"])

        print("Cover trigger:", setup["cover"]["trigger_price"])

        print("Protected stop:", setup["cover"]["protected_stop"])

        print("Invalidation:", round(setup["invalidation"], 2))

        print(
            "Confidence:",
            round(final["confidence"]["score"], 2)
        )

        print("Candidates:", candidate_count)

    # --------------------------------------------------------
    # Inactive decision handling
    # --------------------------------------------------------

    for inactive in (
        "NO_TRADE",
        "ANALYSIS_UNAVAILABLE"
    ):

        fixture = {

            "consolidated_decision": {

                "decision": inactive,

                "trade_setup": None

            },

            "combined_analysis": None

        }

        inactive_result = integrate_cover(
            fixture
        )

        check(

            inactive + " preserved",

            inactive_result["decision"] == inactive

            and inactive_result["trade_setup"] is None

            and validate_final_output(inactive_result)

        )

    # --------------------------------------------------------
    # Final integrity checks
    # --------------------------------------------------------

    after = model_fingerprints()

    check(
        "Model artifact integrity",
        before == after
    )

    check(
        "Original cover source unchanged",
        hashlib.sha256(
            source_path.read_bytes()
        ).hexdigest() == source_before
    )

    check(
        "Both opportunities preserved",
        opportunities == 2
    )

    check(
        "All cover branches passed",
        cover_branch_tests == 8
    )

    check(
        "Expected validation count",
        len(checks) == 50
    )

    # ========================================================
    # 07. FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 65)

    print("FINAL SUMMARY")

    print("=" * 65)

    print(f"Validation checks: {len(checks)}/51")

    print("Original ML models: 3")

    print("Original GRU/LSTM models: 10")

    print("Behavioural GRU models configured: 3")

    print("Original strategies configured: 5")

    print("Original opportunities: 2/2")

    print("Total candidates:", total_candidates)

    print("Cover branch tests: 8/8")

    print(
        "Saved artifacts unchanged:",
        f"{len(after)}/{len(before)}"
    )

    print("Original strategy authority: PRESERVED")

    print("Original cover integration: COMPLETED")

    print("Entry, SL and target: PRESERVED")

    print("Confidence reporting: PRESERVED")

    print("Additional NO_TRADE filters: NO")

    print("Direction override: NO")

    print("New training requested: NO")

    print("Automatic trading: NO")

    print("Profitability verified: NO")

    print("Production ready: NO")

    print(
        "Runtime:",
        round(time.perf_counter() - START, 2),
        "seconds"
    )

    print("FINAL COMBINED ENGINE: PASSED")

    print("=" * 65)


if __name__ == "__main__":

    self_test()