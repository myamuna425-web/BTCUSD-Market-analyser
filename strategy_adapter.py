# ============================================================
# STEP 9I.2A — STRATEGY ADAPTER COMPATIBILITY FIX
# ============================================================

import pandas as pd
import numpy as np

from btcusd_strategy_engine import evaluate
from btcusd_five_strategy_rules import PRIORITY


# ============================================================
# 01. ORIGINAL DIRECTION NORMALIZATION
# ============================================================

def normalize_original_direction(original):

    raw = original["signal"]

    # Preserve original active directions.

    if raw in ("BUY", "SELL"):

        return raw

    # Normalize only the documented original NO TRADE label.

    if raw == "NO TRADE":

        if original["eligible_candidates"]:

            raise ValueError(
                "NO TRADE contains eligible candidates"
            )

        inactive_fields = (

            "strategy",
            "entry",
            "stop",
            "target",
            "rr",
            "expiry_utc"

        )

        if any(
            original[key] is not None
            for key in inactive_fields
        ):

            raise ValueError(
                "Inconsistent original NO TRADE result"
            )

        return "NO_TRADE"

    # Never convert an unknown direction into NO_TRADE.

    raise ValueError(
        f"Unexpected original strategy signal: {raw!r}"
    )


# ============================================================
# 02. ORIGINAL STRATEGY ADAPTER
# ============================================================

def analyze_original_strategies(history, decision_time):

    decision = pd.Timestamp(decision_time)

    if decision.tzinfo is None:

        raise ValueError(
            "Decision time must be timezone-aware"
        )

    decision = decision.tz_convert("UTC")

    result = {

        "available_strategies": list(PRIORITY),

        "decision_time": decision.isoformat(),

        "evaluation_completed": False,

        "diagnostic_only": True,

        "production_ready": False,

        "eligible_candidates": [],

        "selected_strategy": None,

        "direction": None,

        "original_entry": None,

        "original_stop_loss": None,

        "original_target": None,

        "original_risk_reward": None,

        "cover_trigger": None,

        "cover_stop": None,

        "reason": None

    }

    # Preserve the original hourly decision boundary.

    if decision != decision.floor("h"):

        result["status"] = (
            "OUTSIDE_ORIGINAL_DECISION_BOUNDARY"
        )

        result["reason"] = (
            "Original strategy evaluation requires "
            "an hourly UTC decision boundary."
        )

        return result

    try:

        original = evaluate(
            history,
            decision
        )

        # Compatibility correction.
        # Original strategy output remains unchanged.

        direction = normalize_original_direction(
            original
        )

        result.update({

            "status": "EVALUATED",

            "evaluation_completed": True,

            "eligible_candidates":
                original["eligible_candidates"],

            "selected_strategy":
                original["strategy"],

            "direction":
                direction,

            "original_entry":
                original["entry"],

            "original_stop_loss":
                original["stop"],

            "original_target":
                original["target"],

            "original_risk_reward":
                original["rr"],

            "atr_1h_14":
                original["atr_1h_14"],

            "momentum_3h_atr":
                original["momentum_3h_atr"],

            "plus_di_4h":
                original["plus_di_4h"],

            "minus_di_4h":
                original["minus_di_4h"],

            "relative_volatility":
                original["relative_volatility"],

            "decision_key":
                original["decision_key"],

            "reason":
                original["reason"],

            "original_result":
                original

        })

    except Exception as exc:

        result["status"] = "EVALUATION_FAILED"

        result["evaluation_completed"] = False

        result["direction"] = None

        result["reason"] = str(exc)

    return result


# ============================================================
# 03. VALIDATION
# ============================================================

def self_test():

    from pathlib import Path
    from copy import deepcopy
    import hashlib

    from practical_market_data import validate_history

    root = Path(__file__).resolve().parent

    checks = []

    def check(name, condition):

        if not bool(condition):

            raise RuntimeError(
                f"FAIL: {name}"
            )

        checks.append(name)

    print("=" * 65)

    print("STEP 9I.2A - STRATEGY ADAPTER FIX")

    print("=" * 65)

    # --------------------------------------------------------
    # A. ORIGINAL DIRECTION LABEL TESTS
    # --------------------------------------------------------

    inactive = {

        "signal": "NO TRADE",

        "eligible_candidates": [],

        "strategy": None,

        "entry": None,

        "stop": None,

        "target": None,

        "rr": None,

        "expiry_utc": None

    }

    original_copy = deepcopy(inactive)

    check(

        "Original NO TRADE normalization",

        normalize_original_direction(inactive)
        == "NO_TRADE"

    )

    check(

        "Original output unchanged",

        inactive == original_copy

    )

    for direction in ("BUY", "SELL"):

        fixture = dict(
            inactive,
            signal=direction
        )

        check(

            direction + " label preserved",

            normalize_original_direction(fixture)
            == direction

        )

    # --------------------------------------------------------
    # B. INVALID DIRECTION AND INCONSISTENCY TESTS
    # --------------------------------------------------------

    invalid_fixtures = [

        dict(inactive, signal=None),

        dict(inactive, signal="UNKNOWN"),

        dict(inactive, signal="NO_TRADE"),

        dict(
            inactive,
            eligible_candidates=[
                {
                    "strategy": "CONTINUATION",
                    "direction": "BUY"
                }
            ]
        ),

        dict(inactive, entry=48500.0)

    ]

    for index, fixture in enumerate(
        invalid_fixtures,
        start=1
    ):

        rejected = False

        try:

            normalize_original_direction(
                fixture
            )

        except ValueError:

            rejected = True

        check(

            f"Invalid result rejected {index}",

            rejected

        )

    # --------------------------------------------------------
    # C. ORIGINAL BUY AND SELL REGRESSION TESTS
    # --------------------------------------------------------

    decision = pd.Timestamp(

        "2026-12-01 12:00:00",

        tz="UTC"

    )

    for direction in ("BUY", "SELL"):

        sign = 1 if direction == "BUY" else -1

        n = 4096

        times = pd.date_range(

            end=decision - pd.Timedelta(minutes=15),

            periods=n,

            freq="15min"

        )

        close = (
            80000 + sign * np.arange(n) * 5.0
        )

        open_price = close - sign * 5.0

        history = pd.DataFrame({

            "time": times,

            "open": open_price,

            "high":
                np.maximum(open_price, close) + 2,

            "low":
                np.minimum(open_price, close) - 2,

            "close": close,

            "volume": 500.0

        })

        i = history.index[-1]

        o = history.loc[i, "open"]

        c = o + sign * 100

        history.loc[i, "close"] = c

        history.loc[i, "high"] = max(o, c) + 5

        history.loc[i, "low"] = min(o, c) - 5

        raw = evaluate(
            history,
            decision
        )

        adapted = analyze_original_strategies(

            history,

            decision

        )

        check(

            direction + " original opportunity preserved",

            adapted["evaluation_completed"]

            and raw["signal"] == direction

            and adapted["direction"] == direction

        )

        check(

            direction + " original geometry preserved",

            adapted["original_entry"] == raw["entry"]

            and adapted["original_stop_loss"] == raw["stop"]

            and adapted["original_target"] == raw["target"]

            and adapted["selected_strategy"] == raw["strategy"]

        )

        check(

            direction + " raw result preserved",

            adapted["original_result"] == raw

        )

    # --------------------------------------------------------
    # D. ORIGINAL HOURLY BOUNDARY
    # --------------------------------------------------------

    boundary = analyze_original_strategies(

        history,

        decision + pd.Timedelta(minutes=15)

    )

    check(

        "Hourly boundary preserved",

        boundary["status"]
        == "OUTSIDE_ORIGINAL_DECISION_BOUNDARY"

        and not boundary["evaluation_completed"]

        and boundary["direction"] is None

    )

    # --------------------------------------------------------
    # E. TECHNICAL FAILURE HANDLING
    # --------------------------------------------------------

    failed = analyze_original_strategies(

        history.iloc[0:0].copy(),

        decision

    )

    check(

        "Technical failure remains unavailable",

        failed["status"] == "EVALUATION_FAILED"

        and not failed["evaluation_completed"]

        and failed["direction"] is None

    )

    # --------------------------------------------------------
    # F. ACTUAL MARKET SNAPSHOT VALIDATION
    # --------------------------------------------------------

    snapshot = (

        root

        / "Practical_Market_Test"

        / "BTCUSD_15M_20261207_090000_UTC.csv"

    )

    expected_hash = (

        "4d44af0cf16714e1d750683703b2a6d6d9"

        "f9bb64791853f6d263351931971f71"

    )

    fingerprint = hashlib.sha256(

        snapshot.read_bytes()

    ).hexdigest()

    check(

        "Actual snapshot fingerprint",

        fingerprint == expected_hash

    )

    actual_history = pd.read_csv(snapshot)

    actual_history["time"] = pd.to_datetime(

        actual_history["time"],

        utc=True

    )

    actual_decision = pd.Timestamp(

        "2026-12-07 09:00:00",

        tz="UTC"

    )

    validation = validate_history(

        actual_history,

        actual_decision

    )

    check(

        "Actual market data validation",

        validation["checks"] == 23

    )

    raw_actual = evaluate(

        actual_history,

        actual_decision

    )

    adapted_actual = analyze_original_strategies(

        actual_history,

        actual_decision

    )

    check(

        "Actual strategy evaluation completed",

        adapted_actual["evaluation_completed"]

    )

    check(

        "Actual direction compatibility",

        adapted_actual["direction"]

        == normalize_original_direction(raw_actual)

    )

    check(

        "Actual original result preserved",

        adapted_actual["original_result"]
        == raw_actual

    )

    check(

        "Actual opportunity status preserved",

        bool(raw_actual["eligible_candidates"])

        ==

        (adapted_actual["direction"] in ("BUY", "SELL"))

    )

    check(

        "Actual snapshot unchanged",

        hashlib.sha256(
            snapshot.read_bytes()
        ).hexdigest() == fingerprint

    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 65)

    print("FINAL SUMMARY")

    print("=" * 65)

    print(
        f"Validation checks: {len(checks)}/24"
    )

    print(
        "Original strategy signal:",
        repr(raw_actual["signal"])
    )

    print(
        "Normalized direction:",
        adapted_actual["direction"]
    )

    print(
        "Eligible candidates:",
        len(raw_actual["eligible_candidates"])
    )

    print(
        "Evaluation completed:",
        adapted_actual["evaluation_completed"]
    )

    print(
        "Strategy reason:",
        adapted_actual["reason"]
    )

    print("BUY regression: PASSED")

    print("SELL regression: PASSED")

    print("NO TRADE compatibility: PASSED")

    print("Invalid direction handling: PASSED")

    print("Technical failure handling: PASSED")

    print("Original strategy rules changed: NO")

    print("Additional NO_TRADE filters: NO")

    print("Direction override: NO")

    print("New training: NO")

    print("Automatic trading: NO")

    print("STRATEGY ADAPTER FIX: PASSED")

    print("=" * 65)


if __name__ == "__main__":

    self_test()