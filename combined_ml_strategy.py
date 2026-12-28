# ============================================================
# STEP 9H.2 — COMBINED ML AND STRATEGY INTEGRATION
# ============================================================

from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

from ml_engine import (
    MLEngine,
    MODEL_ORDER,
    create_test_history,
)

from strategy_adapter import analyze_original_strategies


ROOT = Path(__file__).resolve().parent

VALID_CLASSES = ("BUY", "SELL", "NO_TRADE")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


# ============================================================
# 01. DIAGNOSTIC RELATIONSHIP
# ============================================================

def compare_directions(ml_direction, strategy):

    require(
        ml_direction in VALID_CLASSES,
        "Invalid ML direction."
    )

    if not strategy["evaluation_completed"]:
        return "STRATEGY_UNAVAILABLE"

    direction = strategy["direction"]

    require(
        direction in VALID_CLASSES,
        "Invalid strategy direction."
    )

    if ml_direction == direction:
        return "AGREEMENT"

    if direction == "NO_TRADE":
        return "ORIGINAL_STRATEGY_NO_TRADE"

    if ml_direction == "NO_TRADE":
        return "ML_NO_TRADE_STRATEGY_ACTIVE"

    return "DIRECTIONAL_CONFLICT"


# ============================================================
# 02. COMBINED ENGINE
# ============================================================

class CombinedMLStrategy:

    def __init__(self, root, trusted_local_models=False):

        self.root = Path(root).resolve()

        self.ml = MLEngine(
            project_root=self.root,
            trusted_local_models=trusted_local_models
        )

        self.ml.load_models()

    def analyze(self, history, decision_time):

        decision = pd.Timestamp(decision_time)

        require(
            decision.tzinfo is not None,
            "Timezone-aware decision required."
        )

        decision = decision.tz_convert("UTC")

        frame = history.copy()

        if pd.api.types.is_numeric_dtype(frame["time"]):
            frame["time"] = pd.to_datetime(
                frame["time"], unit="s", utc=True
            )
        else:
            frame["time"] = pd.to_datetime(
                frame["time"], utc=True
            )

        frame = frame.loc[
            frame["time"] + pd.Timedelta(minutes=15)
            <= decision
        ].sort_values("time").reset_index(drop=True)

        require(len(frame) > 0, "No completed candles.")

        # Original ML inference
        ml_result = self.ml.analyze_history(
            frame,
            decision,
            diagnostic_only=True
        )

        # Original strategy evaluation
        strategy = analyze_original_strategies(
            frame,
            decision
        )

        require(
            ml_result.decision_time == decision,
            "ML timestamp mismatch."
        )

        require(
            pd.Timestamp(strategy["decision_time"]) == decision,
            "Strategy timestamp mismatch."
        )

        require(
            set(ml_result.predictions) == set(MODEL_ORDER),
            "Incomplete ML predictions."
        )

        require(
            ml_result.primary_direction
            == ml_result.predictions[
                "Frozen25"
            ].predicted_class,
            "Primary direction changed."
        )

        relationship = compare_directions(
            ml_result.primary_direction,
            strategy
        )

        active = (
            strategy["evaluation_completed"]
            and strategy["direction"] in ("BUY", "SELL")
        )

        original_setup = None

        if active:

            entry = float(strategy["original_entry"])
            stop = float(strategy["original_stop_loss"])
            target = float(strategy["original_target"])

            direction = strategy["direction"]

            require(
                np.isfinite([entry, stop, target]).all(),
                "Invalid original geometry."
            )

            if direction == "BUY":
                require(
                    stop < entry < target,
                    "Invalid BUY geometry."
                )
            else:
                require(
                    target < entry < stop,
                    "Invalid SELL geometry."
                )

            original_setup = {
                "direction": direction,
                "strategy": strategy["selected_strategy"],
                "entry": entry,
                "stop": stop,
                "target": target,
                "risk_points": abs(entry - stop),
                "reward_points": abs(target - entry)
            }

        return {
            "decision_time": decision,
            "ml_analysis": ml_result.to_dict(),
            "strategy_analysis": strategy,
            "relationship": relationship,
            "original_opportunity": active,
            "original_setup": original_setup,
            "optimization_eligible": active,
            "official_decision": None,
            "official_trade_setup": None,
            "diagnostic_only": True,
            "additional_no_trade_filter": False,
            "direction_override": False,
            "new_training": False,
            "automatic_trading": False,
            "production_ready": False
        }


# ============================================================
# 03. SYNTHETIC STRATEGY TEST DATA
# ============================================================

def directional_history(direction):

    decision = pd.Timestamp(
        "2026-12-01 12:00:00",
        tz="UTC"
    )

    n = 4096
    sign = 1 if direction == "BUY" else -1

    times = pd.date_range(
        end=decision - pd.Timedelta(minutes=15),
        periods=n,
        freq="15min"
    )

    close = 80000 + sign * np.arange(n) * 5.0
    open_price = close - sign * 5.0

    history = pd.DataFrame({
        "time": times,
        "open": open_price,
        "high": np.maximum(open_price, close) + 2,
        "low": np.minimum(open_price, close) - 2,
        "close": close,
        "volume": 500.0
    })

    i = history.index[-1]

    o = history.loc[i, "open"]
    c = o + sign * 100

    history.loc[i, "close"] = c
    history.loc[i, "high"] = max(o, c) + 5
    history.loc[i, "low"] = min(o, c) - 5

    return history, decision


# ============================================================
# 04. VALIDATION
# ============================================================

def self_test():

    print("=" * 65)
    print("STEP 9H.2 - ML AND STRATEGY INTEGRATION")
    print("=" * 65)

    engine = CombinedMLStrategy(
        ROOT,
        trusted_local_models=True
    )

    checks = {}

    # Test all nine direction combinations.

    expected = {
        ("BUY", "BUY"): "AGREEMENT",
        ("SELL", "SELL"): "AGREEMENT",
        ("NO_TRADE", "NO_TRADE"): "AGREEMENT",
        ("BUY", "SELL"): "DIRECTIONAL_CONFLICT",
        ("SELL", "BUY"): "DIRECTIONAL_CONFLICT",
        ("BUY", "NO_TRADE"): "ORIGINAL_STRATEGY_NO_TRADE",
        ("SELL", "NO_TRADE"): "ORIGINAL_STRATEGY_NO_TRADE",
        ("NO_TRADE", "BUY"): "ML_NO_TRADE_STRATEGY_ACTIVE",
        ("NO_TRADE", "SELL"): "ML_NO_TRADE_STRATEGY_ACTIVE"
    }

    for ml_direction, strategy_direction in product(
        VALID_CLASSES, repeat=2
    ):

        strategy = {
            "evaluation_completed": True,
            "direction": strategy_direction
        }

        actual = compare_directions(
            ml_direction,
            strategy
        )

        checks[
            f"Relationship {ml_direction}/{strategy_direction}"
        ] = actual == expected[
            (ml_direction, strategy_direction)
        ]

    checks["Unavailable is not NO_TRADE"] = (
        compare_directions(
            "BUY",
            {"evaluation_completed": False}
        ) == "STRATEGY_UNAVAILABLE"
    )

    # Actual frozen ML inference and original strategies.

    results = []

    for direction in ("BUY", "SELL"):

        history, decision = directional_history(direction)

        original = analyze_original_strategies(
            history, decision
        )

        result = engine.analyze(history, decision)

        results.append(result)

        setup = result["original_setup"]

        checks[f"{direction} opportunity preserved"] = (
            result["original_opportunity"]
            and result["optimization_eligible"]
            and setup is not None
            and setup["direction"] == direction
        )

        checks[f"{direction} strategy preserved"] = (
            setup is not None
            and setup["strategy"]
            == original["selected_strategy"]
        )

        checks[f"{direction} geometry preserved"] = (
            setup is not None
            and setup["entry"] == original["original_entry"]
            and setup["stop"] == original["original_stop_loss"]
            and setup["target"] == original["original_target"]
        )

        checks[f"{direction} three ML predictions"] = (
            len(result["ml_analysis"]["predictions"]) == 3
        )

        print(
            f"{direction} test | "
            f"ML: {result['ml_analysis']['primary_direction']} | "
            f"Strategy: {original['direction']} | "
            f"{result['relationship']}"
        )

    # Original hourly strategy boundary.

    history, decision = directional_history("BUY")

    boundary = engine.analyze(
        history,
        decision - pd.Timedelta(minutes=15)
    )

    results.append(boundary)

    checks["Hourly boundary preserved"] = (
        boundary["strategy_analysis"]["status"]
        == "OUTSIDE_ORIGINAL_DECISION_BOUNDARY"
        and boundary["relationship"]
        == "STRATEGY_UNAVAILABLE"
        and boundary["original_setup"] is None
    )

    # Global restrictions.

    checks["Model integrity"] = all(
        engine.ml.verify_integrity().values()
    )

    checks["No direction override"] = all(
        not r["direction_override"] for r in results
    )

    checks["No additional NO_TRADE filter"] = all(
        not r["additional_no_trade_filter"]
        for r in results
    )

    checks["Official decision protected"] = all(
        r["official_decision"] is None
        and r["official_trade_setup"] is None
        for r in results
    )

    checks["Production readiness protected"] = all(
        not r["production_ready"] for r in results
    )

    passed = sum(bool(v) for v in checks.values())

    print("\n" + "=" * 65)
    print("FINAL SUMMARY")
    print("=" * 65)

    for name, value in checks.items():
        if not value:
            print("[FAIL]", name)

    print(f"Validation checks: {passed}/{len(checks)}")
    print("Direction combinations tested: 9")
    print("Original ML models:", len(engine.ml.models))
    print("Original strategies: 5")
    print("New training: NO")
    print("Additional NO_TRADE filters: NO")
    print("Direction override: NO")
    print("Official decision generated: NO")
    print("Profitability verified: NO")
    print("Production ready: NO")

    require(
        all(checks.values()),
        "COMBINED ML AND STRATEGY: FAILED"
    )

    print("COMBINED ML AND STRATEGY: PASSED")
    print("=" * 65)


if __name__ == "__main__":
    self_test()