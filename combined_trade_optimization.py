# ============================================================
# STEP 9H.4 — STATISTICAL AND BEHAVIOURAL GRU INTEGRATION
# ============================================================

from pathlib import Path
from contextlib import redirect_stdout
from copy import deepcopy

import io
import hashlib
import math

import numpy as np
import pandas as pd

from combined_original_dl import (
    CombinedOriginalDL,
    corrected_history
)

from fresh_candle_gru_test import FreshCandleScoring


ROOT = Path(__file__).resolve().parent

INTERVAL = pd.Timedelta(minutes=15)

ATOL = 1e-12


# ============================================================
# 01. VALIDATION HELPERS
# ============================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def compare_predictions(a, b):

    if isinstance(a, dict) and isinstance(b, dict):

        return (
            a.keys() == b.keys()
            and all(
                compare_predictions(a[k], b[k])
                for k in a
            )
        )

    if isinstance(a, (float, np.floating)):

        if not isinstance(b, (float, np.floating)):
            return False

        return math.isclose(
            float(a),
            float(b),
            rel_tol=0,
            abs_tol=ATOL
        )

    return a == b


# ============================================================
# 02. MARKET DATA ADAPTER
# ============================================================

def prepare_optimization_history(
    history,
    decision_time
):

    decision = pd.Timestamp(decision_time)

    require(
        decision.tzinfo is not None,
        "Timezone-aware decision required."
    )

    decision = decision.tz_convert("UTC")

    frame = history.copy()

    if pd.api.types.is_numeric_dtype(frame["time"]):

        frame["time"] = pd.to_datetime(
            frame["time"],
            unit="s",
            utc=True
        )

    else:

        frame["time"] = pd.to_datetime(
            frame["time"],
            utc=True
        )

    frame = frame.rename(columns={

        "time": "Open_Time",
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "volume": "Volume"

    })

    frame["Close_Time"] = (
        frame["Open_Time"] + INTERVAL
    )

    frame = (
        frame.loc[
            frame["Close_Time"] <= decision
        ]
        .sort_values("Open_Time")
        .reset_index(drop=True)
    )

    require(
        len(frame) >= 64,
        "Insufficient completed candles."
    )

    require(
        frame["Close_Time"].iloc[-1] == decision,
        "Latest completed candle mismatch."
    )

    require(
        frame["Open_Time"].is_unique,
        "Duplicate candle timestamps."
    )

    require(
        frame["Open_Time"]
        .diff()
        .dropna()
        .eq(INTERVAL)
        .all(),
        "Non-contiguous candle history."
    )

    return frame


# ============================================================
# 03. ORIGINAL OPPORTUNITY ADAPTER
# ============================================================

def prepare_original_setup(
    combined,
    history,
    decision_time
):

    original = combined["original_setup"]

    require(
        original is not None,
        "Original opportunity unavailable."
    )

    decision = pd.Timestamp(
        decision_time
    ).tz_convert("UTC")

    direction = original["direction"]

    strategy = original["strategy"]

    entry = float(original["entry"])

    stop = float(original["stop"])

    target = float(original["target"])

    require(
        direction in ("BUY", "SELL"),
        "Invalid original direction."
    )

    sign = 1 if direction == "BUY" else -1

    risk = sign * (entry - stop)

    reward = sign * (target - entry)

    require(
        risk > 0 and reward > 0,
        "Invalid original trade geometry."
    )

    require(
        np.isclose(
            risk,
            original["risk_points"],
            atol=1e-8,
            rtol=0
        ),
        "Original risk mismatch."
    )

    # Deterministic diagnostic opportunity identity.
    # This does not replace the historical signal IDs.

    identity = (
        f"BTCUSD|{decision.isoformat()}|"
        f"{strategy}|{direction}"
    )

    signal_id = (
        "LIVE_DIAGNOSTIC_"
        + hashlib.sha256(
            identity.encode("utf-8")
        ).hexdigest()[:24]
    )

    return {

        "Signal_ID": signal_id,

        "Decision_Time": decision,

        "Strategy": strategy,

        "Original_Direction": direction,

        "Original_Entry": entry,

        "Original_Stop": stop,

        "Original_Target": target,

        "Original_Risk": risk,

        # Original one-hour entry validity.
        "Original_Validity_Bars": 4,

        "Market_Close": float(
            history["Close"].iloc[-1]
        )

    }


# ============================================================
# 04. COMPLETE OPTIMIZATION ENGINE
# ============================================================

class CombinedTradeOptimization:

    def __init__(
        self,
        root,
        trusted_local_models=False
    ):

        require(
            trusted_local_models,
            "Trusted local model approval required."
        )

        self.root = Path(root).resolve()

        self.combined = CombinedOriginalDL(

            self.root,

            trusted_local_models=True

        )

        self.optimizer = FreshCandleScoring(
            self.root
        )

    def analyze(self, history, decision_time):

        decision = pd.Timestamp(decision_time)

        require(
            decision.tzinfo is not None,
            "Timezone-aware decision required."
        )

        decision = decision.tz_convert("UTC")

        # A. Original ML + strategy + DL analysis

        result = self.combined.analyze(
            history,
            decision
        )

        original_snapshot = deepcopy(
            result["original_setup"]
        )

        # B. Preserve original NO_TRADE or unavailable
        # situations without creating new opportunities.

        if not result["original_opportunity"]:

            result["trade_optimization"] = {

                "status": "NO_ORIGINAL_OPPORTUNITY",

                "selected": None,

                "candidate_count": 0,

                "additional_no_trade_filter": False,

                "direction_override": False,

                "diagnostic_only": True,

                "production_ready": False

            }

            return result

        # C. Prepare completed OHLCV history

        prepared = prepare_optimization_history(
            history,
            decision
        )

        # D. Convert original strategy opportunity

        original = prepare_original_setup(

            result,

            prepared,

            decision

        )

        # E. Reuse validated frozen optimization engine

        optimization = self.optimizer.analyze(

            prepared,

            original

        )

        candidates = optimization["Candidates"]

        ranked = optimization["Ranked"]

        selected = optimization["Selected"]

        require(
            isinstance(selected, pd.DataFrame),
            "Unexpected selected setup format."
        )

        require(
            len(selected) == 1,
            "Expected exactly one selected setup."
        )

        require(
            len(candidates) > 1,
            "Candidate generation incomplete."
        )

        require(
            len(ranked) == len(candidates),
            "Candidate scoring count mismatch."
        )

        require(
            candidates["Candidate_ID"].is_unique,
            "Duplicate candidate IDs."
        )

        require(
            candidates[
                "Is_Exact_Original_Control"
            ].sum() == 1,
            "Original control candidate missing."
        )

        row = selected.iloc[0].to_dict()

        require(
            row["Signal_ID"] == original["Signal_ID"],
            "Original opportunity identity changed."
        )

        require(
            row["Strategy"] == original["Strategy"],
            "Original strategy changed."
        )

        require(
            row["Original_Direction"]
            == original["Original_Direction"],
            "Original direction changed."
        )

        require(
            float(row["Candidate_Risk_Points"])
            <= original["Original_Risk"] + 1e-8,
            "Original risk limit exceeded."
        )

        require(
            result["original_setup"]
            == original_snapshot,
            "Original setup was modified."
        )

        require(
            result["official_decision"] is None
            and result["official_trade_setup"] is None,
            "Official decision protection failed."
        )

        # F. Store optimization separately.
        # Do not overwrite the original trade setup.

        result["trade_optimization"] = {

            "status": "DIAGNOSTIC_COMPLETE",

            "signal_id": original["Signal_ID"],

            "original": original,

            "selected": row,

            "candidates": candidates,

            "ranked": ranked,

            "candidate_count": len(candidates),

            "sequence_shape": np.asarray(
                optimization["Sequence"]
            ).shape,

            "original_risk": original["Original_Risk"],

            "optimized_risk": float(
                row["Candidate_Risk_Points"]
            ),

            "original_opportunity_preserved": True,

            "additional_no_trade_filter": False,

            "direction_override": False,

            "new_training": False,

            "diagnostic_only": True,

            "production_ready": False

        }

        return result


# ============================================================
# 05. INTEGRATION SELF-TEST
# ============================================================

def self_test():

    print("=" * 65)

    print(
        "STEP 9H.4 - STATISTICAL AND "
        "BEHAVIOURAL GRU INTEGRATION"
    )

    print("=" * 65)

    checks = {}

    total_candidates = 0

    total_selected = 0

    with redirect_stdout(io.StringIO()):

        engine = CombinedTradeOptimization(

            ROOT,

            trusted_local_models=True

        )

    for direction in ("BUY", "SELL"):

        history, decision = corrected_history(
            direction
        )

        # Independent baseline before optimization.

        baseline = engine.combined.combined.analyze(

            history,

            decision

        )

        result = engine.analyze(

            history,

            decision

        )

        opt = result["trade_optimization"]

        selected = opt["selected"]

        original = opt["original"]

        candidates = opt["candidates"]

        ranked = opt["ranked"]

        prefix = direction + " | "

        total_candidates += opt["candidate_count"]

        total_selected += int(
            selected is not None
        )

        # ----------------------------------------------------
        # A. Preserve original components
        # ----------------------------------------------------

        checks[prefix + "ML preserved"] = (
            compare_predictions(

                baseline["ml_analysis"]["predictions"],

                result["ml_analysis"]["predictions"]

            )
        )

        checks[prefix + "Original setup preserved"] = (
            baseline["original_setup"]
            == result["original_setup"]
        )

        checks[prefix + "Original DL models"] = (
            result["original_dl_analysis"]["model_count"]
            == 10
        )

        checks[prefix + "Opportunity preserved"] = (
            result["original_opportunity"]
            and opt["original_opportunity_preserved"]
        )

        # ----------------------------------------------------
        # B. Behavioural sequence and candidate validation
        # ----------------------------------------------------

        checks[prefix + "Behavioural sequence"] = (
            opt["sequence_shape"] == (64, 38)
        )

        checks[prefix + "Candidates generated"] = (
            len(candidates) > 1
        )

        checks[prefix + "All candidates scored"] = (
            len(candidates) == len(ranked)
        )

        checks[prefix + "Unique candidate IDs"] = (
            candidates["Candidate_ID"].is_unique
        )

        checks[prefix + "Original control retained"] = (
            candidates[
                "Is_Exact_Original_Control"
            ].sum() == 1
        )

        checks[prefix + "One selected setup"] = (
            selected is not None
        )

        # ----------------------------------------------------
        # C. Direction, strategy and risk preservation
        # ----------------------------------------------------

        checks[prefix + "Direction preserved"] = (
            selected["Original_Direction"]
            == direction
        )

        checks[prefix + "Strategy preserved"] = (
            selected["Strategy"]
            == original["Strategy"]
        )

        checks[prefix + "Risk limit preserved"] = (
            opt["optimized_risk"]
            <= opt["original_risk"] + 1e-8
        )

        entry = float(
            selected["Candidate_Entry"]
        )

        stop = float(
            selected["Candidate_Stop"]
        )

        target = float(
            selected["Candidate_Target"]
        )

        sign = 1 if direction == "BUY" else -1

        checks[prefix + "Trade geometry"] = (

            sign * (entry - stop) > 0

            and sign * (target - entry) > 0

        )

        # ----------------------------------------------------
        # D. Statistical and GRU scoring
        # ----------------------------------------------------

        checks[prefix + "Statistical scores"] = (

            np.isfinite(
                ranked["Statistical_Score"]
            ).all()

        )

        checks[prefix + "GRU assisted scores"] = (

            np.isfinite(
                ranked["GRU_Assisted_Score"]
            ).all()

        )

        checks[prefix + "Selected candidate exists"] = (

            selected["Candidate_ID"]
            in ranked["Candidate_ID"].values

        )

        # ----------------------------------------------------
        # E. Protected output
        # ----------------------------------------------------

        checks[prefix + "No additional filters"] = (

            not result["additional_no_trade_filter"]

            and not opt["additional_no_trade_filter"]

        )

        checks[prefix + "No direction override"] = (

            not result["direction_override"]

            and not opt["direction_override"]

        )

        checks[prefix + "Official decision protected"] = (

            result["official_decision"] is None

            and result["official_trade_setup"] is None

        )

        checks[prefix + "Production protected"] = (

            not result["production_ready"]

            and not opt["production_ready"]

        )

        print(
            f"{direction} | "
            f"Candidates: {len(candidates)} | "
            f"Original risk: {opt['original_risk']:.2f} | "
            f"Optimized risk: {opt['optimized_risk']:.2f}"
        )

    # --------------------------------------------------------
    # F. Opportunity count preservation
    # --------------------------------------------------------

    checks["Both opportunities preserved"] = (
        total_selected == 2
    )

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

    print("Original ML models: 3")
    print("Original strategies: 5")
    print("Original GRU models: 5")
    print("Original LSTM models: 5")
    print("Behavioural GRU models: 3")
    print("Original DL sequence: 64 x 62")
    print("Behavioural GRU sequence: 64 x 38")
    print("Original opportunities: 2")
    print("Selected opportunities:", total_selected)
    print("Total candidates:", total_candidates)
    print("Statistical scoring: CONNECTED")
    print("Behavioural GRU scoring: CONNECTED")
    print("New training: NO")
    print("Additional NO_TRADE filters: NO")
    print("Direction override: NO")
    print("Official decision generated: NO")
    print("Profitability verified: NO")
    print("Production ready: NO")

    require(
        all(checks.values()),
        "TRADE OPTIMIZATION INTEGRATION: FAILED"
    )

    print(
        "TRADE OPTIMIZATION INTEGRATION: PASSED"
    )

    print("=" * 65)


if __name__ == "__main__":

    self_test()