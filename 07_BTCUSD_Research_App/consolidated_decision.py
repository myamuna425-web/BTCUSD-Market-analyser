# ============================================================
# STEP 9H.5 — CONSOLIDATED DECISION GENERATION
# ============================================================

from pathlib import Path
from contextlib import redirect_stdout
from copy import deepcopy
from itertools import product

import io
import json
import math

import numpy as np
import pandas as pd

from combined_trade_optimization import (
    CombinedTradeOptimization,
    compare_predictions
)

from combined_original_dl import corrected_history


ROOT = Path(__file__).resolve().parent

POLICY = "ORIGINAL_STRATEGY_AUTHORITY_V1"

DIRECTIONS = ("BUY", "SELL", "NO_TRADE")

ATOL = 1e-8


# ============================================================
# 01. VALIDATION HELPERS
# ============================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def finite_number(value, name):

    value = float(value)

    require(
        math.isfinite(value),
        f"Invalid numeric value: {name}"
    )

    return value


# ============================================================
# 02. APPROVED DIRECTION POLICY
# ============================================================

def resolve_direction(
    ml_direction,
    strategy_direction,
    evaluation_completed
):

    if not evaluation_completed:

        return "ANALYSIS_UNAVAILABLE"

    if ml_direction not in DIRECTIONS:

        return "ANALYSIS_UNAVAILABLE"

    if strategy_direction not in DIRECTIONS:

        return "ANALYSIS_UNAVAILABLE"

    # User-approved original strategy authority.

    return strategy_direction


# ============================================================
# 03. ML CONFIDENCE FOR FINAL DIRECTION
# ============================================================

def extract_confidence(ml_analysis, final_direction):

    require(
        final_direction in DIRECTIONS,
        "Invalid confidence direction."
    )

    primary = ml_analysis["predictions"]["Frozen25"]

    probability_keys = {

        "BUY": "probability_buy",

        "SELL": "probability_sell",

        "NO_TRADE": "probability_no_trade"

    }

    probabilities = {

        direction: finite_number(
            primary[key],
            key
        )

        for direction, key in probability_keys.items()

    }

    require(
        all(
            0 <= p <= 1
            for p in probabilities.values()
        ),
        "Invalid ML probability."
    )

    require(
        math.isclose(
            sum(probabilities.values()),
            1.0,
            rel_tol=0,
            abs_tol=1e-6
        ),
        "ML probability sum mismatch."
    )

    return {

        "score": (
            probabilities[final_direction] * 100
        ),

        "source": "Frozen25",

        "direction": final_direction,

        "probabilities": probabilities,

        "calibrated": False,

        "used_as_trade_filter": False,

        "trade_success_probability": False

    }


# ============================================================
# 04. SELECTED SETUP CONVERSION
# ============================================================

def build_trade_setup(
    selected,
    original,
    direction,
    decision_time
):

    require(
        direction in ("BUY", "SELL"),
        "Trade setup requires BUY or SELL."
    )

    require(
        selected["Original_Direction"] == direction,
        "Selected direction mismatch."
    )

    require(
        selected["Strategy"] == original["Strategy"],
        "Selected strategy mismatch."
    )

    require(
        selected["Signal_ID"] == original["Signal_ID"],
        "Selected signal mismatch."
    )

    sign = 1 if direction == "BUY" else -1

    entry = finite_number(
        selected["Candidate_Entry"],
        "Entry"
    )

    stop = finite_number(
        selected["Candidate_Stop"],
        "Stop"
    )

    target = finite_number(
        selected["Candidate_Target"],
        "Target"
    )

    risk = sign * (entry - stop)

    reward = sign * (target - entry)

    require(
        min(entry, stop, target) > 0,
        "Invalid trade prices."
    )

    require(
        risk > 0 and reward > 0,
        "Invalid trade geometry."
    )

    require(
        risk <= float(original["Original_Risk"]) + ATOL,
        "Original risk cap exceeded."
    )

    require(
        math.isclose(
            risk,
            float(selected["Candidate_Risk_Points"]),
            rel_tol=0,
            abs_tol=ATOL
        ),
        "Candidate risk mismatch."
    )

    require(
        math.isclose(
            reward,
            float(selected["Candidate_Reward_Points"]),
            rel_tol=0,
            abs_tol=ATOL
        ),
        "Candidate reward mismatch."
    )

    # --------------------------------------------------------
    # Preserve original cover parameters.
    # --------------------------------------------------------

    cover_enabled = bool(
        selected["Cover_Enabled"]
    )

    activation = finite_number(
        selected["Cover_Activation_Points"],
        "Cover activation"
    )

    lock = finite_number(
        selected["Cover_Lock_Points"],
        "Cover lock"
    )

    cost_adjusted = bool(
        selected["Cover_Cost_Adjusted_BE"]
    )

    cost_rate = finite_number(
        selected["Cover_Execution_Cost_Rate"],
        "Cover execution cost rate"
    )

    require(
        0 <= cost_rate < 1,
        "Invalid cover cost rate."
    )

    cover_trigger = None

    protected_stop = None

    if cover_enabled:

        require(
            0 < activation < reward,
            "Invalid cover activation."
        )

        require(
            0 <= lock < activation,
            "Invalid cover lock."
        )

        cover_trigger = entry + sign * activation

        # Nominal protected stop before execution costs.
        # Preserve the cost-adjusted BE flag separately.
        # Do not invent an exact cost-adjusted stop.

        if not cost_adjusted:

            protected_stop = entry + sign * lock

    else:

        require(
            activation == 0 and lock == 0,
            "Disabled cover contains active parameters."
        )

    # --------------------------------------------------------
    # Preserve entry validity and common replay deadline.
    # --------------------------------------------------------

    validity = int(
        selected["Replay_Validity_Bars"]
    )

    require(
        validity == int(
            original["Original_Validity_Bars"]
        ),
        "Original entry validity changed."
    )

    require(
        validity > 0,
        "Invalid entry validity."
    )

    decision = pd.Timestamp(decision_time)

    require(
        decision.tzinfo is not None,
        "Timezone-aware decision required."
    )

    decision = decision.tz_convert("UTC")

    fill_probability = finite_number(
        selected["Predicted_Execution_Probability"],
        "Execution probability"
    )

    require(
        0 <= fill_probability <= 1,
        "Invalid execution probability."
    )

    return {

        "signal_id": str(
            selected["Signal_ID"]
        ),

        "candidate_id": str(
            selected["Candidate_ID"]
        ),

        "direction": direction,

        "strategy": str(
            selected["Strategy"]
        ),

        "entry": entry,

        "stop_loss": stop,

        "target": target,

        "invalidation": stop,

        "risk_points": risk,

        "reward_points": reward,

        "gross_risk_reward": reward / risk,

        "original_risk_points": float(
            original["Original_Risk"]
        ),

        "reward_300_plus": reward >= 300,

        "cover": {

            "enabled": cover_enabled,

            "method": str(
                selected["Cover_Method"]
            ),

            "trigger_price": cover_trigger,

            "protected_stop": protected_stop,

            "activation_points": activation,

            "lock_points": lock,

            "cost_adjusted_be": cost_adjusted,

            "execution_cost_rate": cost_rate,

            "exact_cost_adjusted_stop_pending": (
                cover_enabled and cost_adjusted
            ),

            "activation_timing": (
                "COMPLETED_CANDLE_NEXT_BAR"
                if cover_enabled
                else None
            )

        },

        "entry_method": str(
            selected["Entry_Method"]
        ),

        "stop_method": str(
            selected["Stop_Method"]
        ),

        "target_method": str(
            selected["Target_Method"]
        ),

        "entry_validity_bars": validity,

        "entry_expiry": (
            decision
            + pd.Timedelta(minutes=15 * validity)
        ).isoformat(),

        "common_execution_deadline": (
            decision
            + pd.Timedelta(minutes=15 * 48)
        ).isoformat(),

        "predicted_execution_probability": (
            fill_probability
        ),

        "predicted_net_points": finite_number(
            selected["Predicted_Net_Points"],
            "Predicted net points"
        ),

        "statistical_score": finite_number(
            selected["Statistical_Score"],
            "Statistical score"
        ),

        "gru_assisted_score": finite_number(
            selected["GRU_Assisted_Score"],
            "GRU assisted score"
        ),

        "trade_authorized": False

    }


# ============================================================
# 05. CONSOLIDATED DECISION BUILDER
# ============================================================

def consolidate(result, decision_time):

    decision = pd.Timestamp(decision_time)

    require(
        decision.tzinfo is not None,
        "Timezone-aware decision required."
    )

    decision = decision.tz_convert("UTC")

    ml = result["ml_analysis"]

    strategy = result["strategy_analysis"]

    ml_direction = ml["primary_direction"]

    strategy_direction = strategy["direction"]

    evaluation_completed = bool(
        strategy["evaluation_completed"]
    )

    final_direction = resolve_direction(

        ml_direction,

        strategy_direction,

        evaluation_completed

    )

    output = {

        "symbol": "BTCUSD",

        "decision_time": decision.isoformat(),

        "decision_policy": POLICY,

        "decision": final_direction,

        "ml_direction": ml_direction,

        "strategy_direction": strategy_direction,

        "relationship": result["relationship"],

        "strategy_authority": True,

        "original_opportunity": bool(
            result["original_opportunity"]
        ),

        "confidence": None,

        "trade_setup": None,

        "reason": None,

        "additional_no_trade_filter": False,

        "dl_direction_override": False,

        "new_training": False,

        "diagnostic_only": True,

        "automatic_trading": False,

        "profitability_verified": False,

        "production_ready": False,

        "trade_authorized": False

    }

    # --------------------------------------------------------
    # A. Technical failure is not NO_TRADE.
    # --------------------------------------------------------

    if final_direction == "ANALYSIS_UNAVAILABLE":

        output["reason"] = (
            strategy.get("reason")
            or "Required analysis unavailable."
        )

        return output

    output["confidence"] = extract_confidence(

        ml,

        final_direction

    )

    # --------------------------------------------------------
    # B. Original strategy NO_TRADE.
    # --------------------------------------------------------

    if final_direction == "NO_TRADE":

        require(
            not result["original_opportunity"],
            "NO_TRADE opportunity inconsistency."
        )

        output["reason"] = (
            "Original strategy produced NO_TRADE."
        )

        return output

    # --------------------------------------------------------
    # C. Original BUY or SELL opportunity.
    # --------------------------------------------------------

    require(
        result["original_opportunity"],
        "Active strategy opportunity missing."
    )

    optimization = result["trade_optimization"]

    require(
        optimization["status"]
        == "DIAGNOSTIC_COMPLETE",
        "Optimization analysis incomplete."
    )

    require(
        optimization["selected"] is not None,
        "Selected trade setup unavailable."
    )

    output["trade_setup"] = build_trade_setup(

        optimization["selected"],

        optimization["original"],

        final_direction,

        decision

    )

    if ml_direction == final_direction:

        output["reason"] = (
            "ML and original strategy agree. "
            "Frozen statistical and behavioural GRU "
            "ranking selected the trade setup."
        )

    else:

        output["reason"] = (
            "Original strategy authority applied. "
            "ML disagreement retained as diagnostic "
            "information without rejecting the opportunity."
        )

    return output


# ============================================================
# 06. FINAL COMBINED ANALYZER
# ============================================================

class ConsolidatedDecisionEngine:

    def __init__(
        self,
        root,
        trusted_local_models=False
    ):

        self.root = Path(root).resolve()

        self.engine = CombinedTradeOptimization(

            self.root,

            trusted_local_models=trusted_local_models

        )

    def analyze(self, history, decision_time):

        try:

            combined = self.engine.analyze(

                history,

                decision_time

            )

            decision = consolidate(

                combined,

                decision_time

            )

            # Keep the approved comparative decision
            # separate from production authorization.

            return {

                "consolidated_decision": decision,

                "combined_analysis": combined

            }

        except Exception as exc:

            return {

                "consolidated_decision": {

                    "symbol": "BTCUSD",

                    "decision_policy": POLICY,

                    "decision": "ANALYSIS_UNAVAILABLE",

                    "trade_setup": None,

                    "confidence": None,

                    "reason": str(exc),

                    "error_type": type(exc).__name__,

                    "diagnostic_only": True,

                    "trade_authorized": False,

                    "production_ready": False

                },

                "combined_analysis": None

            }


# ============================================================
# 07. VALIDATION
# ============================================================

def self_test():

    print("=" * 65)

    print(
        "STEP 9H.5 - CONSOLIDATED DECISION GENERATION"
    )

    print("=" * 65)

    checks = {}

    # --------------------------------------------------------
    # A. All nine approved direction combinations.
    # --------------------------------------------------------

    for ml, strategy in product(
        DIRECTIONS,
        DIRECTIONS
    ):

        checks[f"Policy {ml}/{strategy}"] = (

            resolve_direction(
                ml,
                strategy,
                True
            ) == strategy

        )

    checks["Unavailable strategy"] = (

        resolve_direction(
            "BUY",
            None,
            False
        ) == "ANALYSIS_UNAVAILABLE"

    )

    checks["Invalid ML direction"] = (

        resolve_direction(
            None,
            "BUY",
            True
        ) == "ANALYSIS_UNAVAILABLE"

    )

    checks["Invalid strategy direction"] = (

        resolve_direction(
            "BUY",
            "UNKNOWN",
            True
        ) == "ANALYSIS_UNAVAILABLE"

    )

    # --------------------------------------------------------
    # B. Full BUY and SELL inference.
    # --------------------------------------------------------

    with redirect_stdout(io.StringIO()):

        engine = ConsolidatedDecisionEngine(

            ROOT,

            trusted_local_models=True

        )

    selected_opportunities = 0

    for direction in ("BUY", "SELL"):

        history, decision = corrected_history(
            direction
        )

        result = engine.analyze(
            history,
            decision
        )

        final = result["consolidated_decision"]

        require(
            final["decision"]
            != "ANALYSIS_UNAVAILABLE",
            final["reason"]
        )

        combined = result["combined_analysis"]

        selected = combined[
            "trade_optimization"
        ]["selected"]

        setup = final["trade_setup"]

        prefix = direction + " | "

        selected_opportunities += int(
            setup is not None
        )

        checks[prefix + "Final direction"] = (

            final["decision"] == direction

        )

        checks[prefix + "Strategy authority"] = (

            final["decision"]
            == final["strategy_direction"]

        )

        checks[prefix + "Entry preserved"] = (

            setup["entry"]
            == selected["Candidate_Entry"]

        )

        checks[prefix + "Stop preserved"] = (

            setup["stop_loss"]
            == selected["Candidate_Stop"]

        )

        checks[prefix + "Target preserved"] = (

            setup["target"]
            == selected["Candidate_Target"]

        )

        checks[prefix + "Risk preserved"] = (

            setup["risk_points"]
            <= setup["original_risk_points"] + ATOL

        )

        checks[prefix + "Cover preserved"] = (

            setup["cover"]["enabled"]
            == bool(selected["Cover_Enabled"])

            and setup["cover"]["activation_points"]
            == selected["Cover_Activation_Points"]

            and setup["cover"]["lock_points"]
            == selected["Cover_Lock_Points"]

            and setup["cover"]["cost_adjusted_be"]
            == bool(selected["Cover_Cost_Adjusted_BE"])

            and setup["cover"]["execution_cost_rate"]
            == selected["Cover_Execution_Cost_Rate"]

        )

        checks[prefix + "Validity preserved"] = (

            setup["entry_validity_bars"]
            == selected["Replay_Validity_Bars"]

        )

        checks[prefix + "Confidence valid"] = (

            0 <= final["confidence"]["score"] <= 100

            and final["confidence"]["direction"]
            == direction

            and not final["confidence"][
                "used_as_trade_filter"
            ]

        )

        checks[prefix + "Opportunity preserved"] = (

            final["original_opportunity"]
            and setup is not None

        )

        checks[prefix + "No additional filters"] = (

            not final["additional_no_trade_filter"]

        )

        checks[prefix + "Production protected"] = (

            not final["production_ready"]

            and not final["trade_authorized"]

            and not setup["trade_authorized"]

        )

        # ----------------------------------------------------
        # C. Inject diagnostic ML disagreement.
        # No models or strategy outputs are modified.
        # ----------------------------------------------------

        for alternative in DIRECTIONS:

            if alternative == direction:
                continue

            simulated = dict(combined)

            simulated["ml_analysis"] = dict(
                combined["ml_analysis"]
            )

            simulated["ml_analysis"][
                "primary_direction"
            ] = alternative

            simulated["relationship"] = (

                "ML_NO_TRADE_STRATEGY_ACTIVE"

                if alternative == "NO_TRADE"

                else "DIRECTIONAL_CONFLICT"

            )

            simulated_final = consolidate(

                simulated,

                decision

            )

            checks[
                prefix + "Conflict " + alternative
            ] = (

                simulated_final["decision"]
                == direction

                and simulated_final["trade_setup"]
                == setup

                and simulated_final["confidence"]["score"]
                == final["confidence"]["score"]

            )

        # ----------------------------------------------------
        # D. Compact output.
        # ----------------------------------------------------

        print(
            f"{direction} | "
            f"Final: {final['decision']} | "
            f"Entry: {setup['entry']:.2f} | "
            f"SL: {setup['stop_loss']:.2f} | "
            f"Target: {setup['target']:.2f} | "
            f"ML confidence: "
            f"{final['confidence']['score']:.2f}%"
        )

        checks[prefix + "JSON serialization"] = (

            isinstance(
                json.dumps(
                    final,
                    allow_nan=False
                ),
                str
            )

        )

    # --------------------------------------------------------
    # E. NO_TRADE and unavailable output validation.
    # --------------------------------------------------------

    for completed in (True, False):

        simulated = dict(combined)

        simulated["strategy_analysis"] = dict(
            combined["strategy_analysis"]
        )

        simulated["strategy_analysis"].update({

            "direction": (
                "NO_TRADE" if completed else None
            ),

            "evaluation_completed": completed,

            "reason": (
                "Synthetic strategy status test"
            )

        })

        simulated["original_opportunity"] = False

        simulated["relationship"] = (

            "ORIGINAL_STRATEGY_NO_TRADE"

            if completed

            else "UNAVAILABLE"

        )

        simulated["trade_optimization"] = {

            "status": "NO_ORIGINAL_OPPORTUNITY",

            "selected": None

        }

        final = consolidate(
            simulated,
            decision
        )

        expected = (

            "NO_TRADE"

            if completed

            else "ANALYSIS_UNAVAILABLE"

        )

        checks[f"{expected} output"] = (

            final["decision"] == expected

            and final["trade_setup"] is None

            and not final["trade_authorized"]

        )

    checks["Both opportunities retained"] = (

        selected_opportunities == 2

    )

    # ========================================================
    # 08. FINAL SUMMARY
    # ========================================================

    passed = sum(
        bool(value)
        for value in checks.values()
    )

    print("\n" + "=" * 65)
    print("FINAL SUMMARY")
    print("=" * 65)

    for name, value in checks.items():

        if not value:
            print("[FAIL]", name)

    print(
        f"Validation checks: "
        f"{passed}/{len(checks)}"
    )

    print("Decision policy:", POLICY)

    print("Direction combinations tested: 9")

    print("Original ML models: 3")

    print("Original strategies: 5")

    print("Original GRU models: 5")

    print("Original LSTM models: 5")

    print("Behavioural GRU models: 3")

    print("Original opportunities: 2")

    print(
        "Selected opportunities:",
        selected_opportunities
    )

    print("Consolidated decision: ENABLED")

    print("Optimized trade setup: ENABLED")

    print("ML confidence: ENABLED")

    print("Confidence calibrated: NO")

    print("Cover parameters: PRESERVED")

    print("Exact cost-adjusted cover stop: PENDING")

    print("Additional NO_TRADE filters: NO")

    print("DL direction override: NO")

    print("New training: NO")

    print("Automatic trading: NO")

    print("Profitability verified: NO")

    print("Production ready: NO")

    require(
        all(checks.values()),
        "CONSOLIDATED DECISION: FAILED"
    )

    print("CONSOLIDATED DECISION: PASSED")

    print("=" * 65)


if __name__ == "__main__":

    self_test()