
"""
BTCUSD RESEARCH APP V3
============================================================
FILE 04: statistical_setup.py
VERSION: 3.0.0

Responsibilities:
    - Preserve original strategy and direction.
    - Validate original and statistical price levels.
    - Calculate risk and reward.
    - Calculate cover activation and protected stop.
    - Preserve opportunity identity.
    - Support verified statistical policy integration.

Restrictions:
    - No new statistical calibration.
    - No invented candidate-selection parameters.
    - No direction override.
    - No additional NO_TRADE filters.
    - No forced trade execution.
    - No automatic trading.
============================================================
"""

from dataclasses import dataclass, asdict
from typing import Optional
from collections.abc import Mapping

import math
import json

import numpy as np
import pandas as pd


# ============================================================
# 01. CONFIGURATION
# ============================================================

MODULE_VERSION = "3.0.0"

VALID_DIRECTIONS = (
    "BUY",
    "SELL",
)

VALID_STRATEGIES = (
    "ORIGINAL_WICK",
    "CONTINUATION",
    "PULLBACK",
    "REVERSAL",
    "IMPULSE_PULLBACK",
)

ORIGINAL_ARM = "ORIGINAL_CONTROL"

STATISTICAL_ARM = "STATISTICAL_SETUP"

VALID_ARMS = (
    ORIGINAL_ARM,
    STATISTICAL_ARM,
)

STATISTICAL_POLICY_PARITY_VERIFIED = False


class StatisticalSetupError(ValueError):
    """Statistical setup validation error."""


class StatisticalPolicyUnavailable(RuntimeError):
    """Original candidate selection is unavailable."""


# ============================================================
# 02. OUTPUT CONTRACT
# ============================================================

@dataclass(frozen=True)
class TradeSetup:

    signal_id: str

    decision_time: str

    strategy: str

    direction: str

    setup_type: str

    entry: float

    stop_loss: float

    target: float

    risk_points: float

    reward_points: float

    risk_reward: float

    cover_activation_points: Optional[float]

    cover_lock_points: Optional[float]

    cover_trigger: Optional[float]

    cover_stop: Optional[float]

    source: str

    diagnostic_only: bool = True

    production_ready: bool = False

    def to_dict(self):

        return asdict(self)


# ============================================================
# 03. NUMERICAL VALIDATION
# ============================================================

def finite_float(value, name):

    try:

        number = float(value)

    except (TypeError, ValueError) as exc:

        raise StatisticalSetupError(
            f"{name}: invalid numerical value."
        ) from exc

    if not math.isfinite(number):

        raise StatisticalSetupError(
            f"{name}: non-finite value."
        )

    return number


def positive_float(value, name):

    number = finite_float(
        value,
        name,
    )

    if number <= 0:

        raise StatisticalSetupError(
            f"{name}: must be positive."
        )

    return number


def optional_float(value, name):

    if value is None:
        return None

    if pd.isna(value):
        return None

    return finite_float(
        value,
        name,
    )


def verify_close(
    actual,
    expected,
    name,
    atol=1e-6,
    rtol=1e-9,
):

    actual = finite_float(
        actual,
        name,
    )

    expected = finite_float(
        expected,
        name,
    )

    if not np.isclose(
        actual,
        expected,
        atol=atol,
        rtol=rtol,
    ):

        raise StatisticalSetupError(
            f"{name}: numerical mismatch. "
            f"Actual={actual}, "
            f"Expected={expected}"
        )

    return True


# ============================================================
# 04. IDENTITY VALIDATION
# ============================================================

def normalize_decision_time(value):

    timestamp = pd.Timestamp(value)

    if pd.isna(timestamp):

        raise StatisticalSetupError(
            "Missing decision timestamp."
        )

    if timestamp.tzinfo is None:

        raise StatisticalSetupError(
            "Decision time must contain a timezone."
        )

    return timestamp.tz_convert(
        "UTC"
    ).isoformat()


def validate_direction(direction):

    direction = str(
        direction
    ).strip().upper()

    if direction not in VALID_DIRECTIONS:

        raise StatisticalSetupError(
            f"Invalid directional setup: {direction}"
        )

    return direction


def validate_strategy(strategy):

    strategy = str(
        strategy
    ).strip().upper()

    if strategy not in VALID_STRATEGIES:

        raise StatisticalSetupError(
            f"Unknown original strategy: {strategy}"
        )

    return strategy


def validate_signal_id(signal_id):

    if signal_id is None or pd.isna(signal_id):

        raise StatisticalSetupError(
            "Missing original signal ID."
        )

    signal_id = str(
        signal_id
    ).strip()

    if not signal_id:

        raise StatisticalSetupError(
            "Empty original signal ID."
        )

    return signal_id


# ============================================================
# 05. PRICE GEOMETRY
# ============================================================

def calculate_risk_reward(
    direction,
    entry,
    stop_loss,
    target,
):

    direction = validate_direction(
        direction
    )

    entry = positive_float(
        entry,
        "Entry",
    )

    stop_loss = positive_float(
        stop_loss,
        "Stop loss",
    )

    target = positive_float(
        target,
        "Target",
    )

    if direction == "BUY":

        if not stop_loss < entry < target:

            raise StatisticalSetupError(
                "BUY requires SL < Entry < Target."
            )

        risk_points = (
            entry - stop_loss
        )

        reward_points = (
            target - entry
        )

    else:

        if not target < entry < stop_loss:

            raise StatisticalSetupError(
                "SELL requires Target < Entry < SL."
            )

        risk_points = (
            stop_loss - entry
        )

        reward_points = (
            entry - target
        )

    if risk_points <= 0:

        raise StatisticalSetupError(
            "Invalid risk distance."
        )

    risk_reward = (
        reward_points / risk_points
    )

    return {
        "risk_points": float(risk_points),

        "reward_points": float(reward_points),

        "risk_reward": float(risk_reward),
    }


# ============================================================
# 06. COVER PRICE CALCULATION
# ============================================================

def calculate_cover_prices(
    direction,
    entry,
    target,
    activation_points=None,
    lock_points=None,
):

    direction = validate_direction(
        direction
    )

    entry = positive_float(
        entry,
        "Entry",
    )

    target = positive_float(
        target,
        "Target",
    )

    activation_points = optional_float(
        activation_points,
        "Cover activation points",
    )

    lock_points = optional_float(
        lock_points,
        "Cover lock points",
    )

    if (
        activation_points is None
        and lock_points is None
    ):

        return {
            "cover_activation_points": None,
            "cover_lock_points": None,
            "cover_trigger": None,
            "cover_stop": None,
        }

    if (
        activation_points is None
        or lock_points is None
    ):

        raise StatisticalSetupError(
            "Incomplete cover configuration."
        )

    if activation_points <= 0:

        raise StatisticalSetupError(
            "Cover activation must be positive."
        )

    if lock_points < 0:

        raise StatisticalSetupError(
            "Cover lock cannot be negative."
        )

    if lock_points >= activation_points:

        raise StatisticalSetupError(
            "Cover lock must be below activation."
        )

    if direction == "BUY":

        cover_trigger = (
            entry + activation_points
        )

        cover_stop = (
            entry + lock_points
        )

        if not (
            entry <= cover_stop
            < cover_trigger < target
        ):

            raise StatisticalSetupError(
                "Invalid BUY cover geometry."
            )

    else:

        cover_trigger = (
            entry - activation_points
        )

        cover_stop = (
            entry - lock_points
        )

        if not (
            target < cover_trigger
            < cover_stop <= entry
        ):

            raise StatisticalSetupError(
                "Invalid SELL cover geometry."
            )

    return {
        "cover_activation_points": (
            activation_points
        ),

        "cover_lock_points": (
            lock_points
        ),

        "cover_trigger": float(
            cover_trigger
        ),

        "cover_stop": float(
            cover_stop
        ),
    }


# ============================================================
# 07. VALIDATED SETUP CONSTRUCTION
# ============================================================

def build_trade_setup(
    signal_id,
    decision_time,
    strategy,
    direction,
    entry,
    stop_loss,
    target,
    setup_type,
    cover_activation_points=None,
    cover_lock_points=None,
    source="PROVIDED_PRICE_LEVELS",
):

    signal_id = validate_signal_id(
        signal_id
    )

    decision_time = normalize_decision_time(
        decision_time
    )

    strategy = validate_strategy(
        strategy
    )

    direction = validate_direction(
        direction
    )

    setup_type = str(
        setup_type
    ).strip().upper()

    if setup_type not in VALID_ARMS:

        raise StatisticalSetupError(
            f"Unknown setup type: {setup_type}"
        )

    entry = positive_float(
        entry,
        "Entry",
    )

    stop_loss = positive_float(
        stop_loss,
        "Stop loss",
    )

    target = positive_float(
        target,
        "Target",
    )

    geometry = calculate_risk_reward(
        direction=direction,
        entry=entry,
        stop_loss=stop_loss,
        target=target,
    )

    cover = calculate_cover_prices(
        direction=direction,
        entry=entry,
        target=target,
        activation_points=(
            cover_activation_points
        ),
        lock_points=(
            cover_lock_points
        ),
    )

    return TradeSetup(
        signal_id=signal_id,

        decision_time=decision_time,

        strategy=strategy,

        direction=direction,

        setup_type=setup_type,

        entry=entry,

        stop_loss=stop_loss,

        target=target,

        risk_points=geometry[
            "risk_points"
        ],

        reward_points=geometry[
            "reward_points"
        ],

        risk_reward=geometry[
            "risk_reward"
        ],

        cover_activation_points=cover[
            "cover_activation_points"
        ],

        cover_lock_points=cover[
            "cover_lock_points"
        ],

        cover_trigger=cover[
            "cover_trigger"
        ],

        cover_stop=cover[
            "cover_stop"
        ],

        source=str(source),

        diagnostic_only=True,

        production_ready=False,
    )


# ============================================================
# 08. HISTORICAL RESEARCH ROW ADAPTER
# ============================================================

REQUIRED_RESEARCH_COLUMNS = (
    "Signal_ID",
    "Decision_Time",
    "Strategy",
    "Original_Direction",
    "Arm",
    "Candidate_Entry",
    "Candidate_Stop",
    "Candidate_Target",
    "Candidate_Risk_Points",
    "Candidate_Reward_Points",
    "Cover_Activation_Points",
    "Cover_Lock_Points",
)


def setup_from_research_row(row):

    """
    Reconstruct a previously generated setup.

    Does not generate a new statistical candidate.
    Does not use historical outcome columns.
    """

    if isinstance(row, pd.Series):

        row = row.to_dict()

    if not isinstance(row, Mapping):

        raise StatisticalSetupError(
            "Expected a research row mapping."
        )

    missing = [
        column
        for column in REQUIRED_RESEARCH_COLUMNS
        if column not in row
    ]

    if missing:

        raise StatisticalSetupError(
            f"Missing research columns: {missing}"
        )

    if row.get("Partition") != "TRAIN":

        raise StatisticalSetupError(
            "Only explicit TRAIN research rows "
            "are accepted by this adapter."
        )

    setup = build_trade_setup(
        signal_id=row["Signal_ID"],

        decision_time=row["Decision_Time"],

        strategy=row["Strategy"],

        direction=row["Original_Direction"],

        entry=row["Candidate_Entry"],

        stop_loss=row["Candidate_Stop"],

        target=row["Candidate_Target"],

        setup_type=row["Arm"],

        cover_activation_points=row[
            "Cover_Activation_Points"
        ],

        cover_lock_points=row[
            "Cover_Lock_Points"
        ],

        source="HISTORICAL_TRAIN_RESEARCH",
    )

    verify_close(
        setup.risk_points,

        row["Candidate_Risk_Points"],

        "Historical risk points",
    )

    verify_close(
        setup.reward_points,

        row["Candidate_Reward_Points"],

        "Historical reward points",
    )

    return setup


# ============================================================
# 09. ORIGINAL OPPORTUNITY PRESERVATION
# ============================================================

def validate_opportunity_pair(
    original,
    statistical,
):

    if not isinstance(original, TradeSetup):

        raise StatisticalSetupError(
            "Invalid original setup."
        )

    if not isinstance(statistical, TradeSetup):

        raise StatisticalSetupError(
            "Invalid statistical setup."
        )

    if original.setup_type != ORIGINAL_ARM:

        raise StatisticalSetupError(
            "Expected original control setup."
        )

    if statistical.setup_type != STATISTICAL_ARM:

        raise StatisticalSetupError(
            "Expected statistical setup."
        )

    fields = (
        "signal_id",
        "decision_time",
        "strategy",
        "direction",
    )

    for field in fields:

        original_value = getattr(
            original,
            field,
        )

        statistical_value = getattr(
            statistical,
            field,
        )

        if original_value != statistical_value:

            raise StatisticalSetupError(
                f"Original opportunity changed: {field}"
            )

    return True


# ============================================================
# 10. ORIGINAL RISK CAP VALIDATION
# ============================================================

def validate_original_risk_cap(
    original,
    statistical,
):

    validate_opportunity_pair(
        original,
        statistical,
    )

    tolerance = max(
        1e-8,
        original.risk_points * 1e-9,
    )

    if (
        statistical.risk_points
        > original.risk_points + tolerance
    ):

        raise StatisticalSetupError(
            "Statistical risk exceeds original risk."
        )

    return True


# ============================================================
# 11. SETUP COMPARISON
# ============================================================

def compare_trade_setups(
    original,
    statistical,
):

    validate_opportunity_pair(
        original,
        statistical,
    )

    validate_original_risk_cap(
        original,
        statistical,
    )

    risk_reduction = (
        original.risk_points
        - statistical.risk_points
    )

    reward_difference = (
        statistical.reward_points
        - original.reward_points
    )

    rr_difference = (
        statistical.risk_reward
        - original.risk_reward
    )

    if original.direction == "BUY":

        entry_improvement = (
            original.entry
            - statistical.entry
        )

    else:

        entry_improvement = (
            statistical.entry
            - original.entry
        )

    return {
        "signal_id": original.signal_id,

        "decision_time": original.decision_time,

        "strategy": original.strategy,

        "direction": original.direction,

        "original": original.to_dict(),

        "statistical": statistical.to_dict(),

        "entry_improvement_points": float(
            entry_improvement
        ),

        "risk_reduction_points": float(
            risk_reduction
        ),

        "risk_reduction_percent": float(
            risk_reduction
            / original.risk_points
            * 100
        ),

        "reward_difference_points": float(
            reward_difference
        ),

        "risk_reward_difference": float(
            rr_difference
        ),

        "original_opportunity_preserved": True,

        "original_risk_cap_preserved": True,

        "additional_no_trade_filter": False,

        "direction_override_applied": False,

        "execution_guaranteed": False,

        "profitability_verified": False,

        "production_ready": False,
    }


# ============================================================
# 12. STATISTICAL SETUP ENGINE
# ============================================================

class StatisticalSetupEngine:

    def __init__(self):

        self.module_version = MODULE_VERSION

        self.policy_parity_verified = (
            STATISTICAL_POLICY_PARITY_VERIFIED
        )

    # --------------------------------------------------------
    # Original control validation
    # --------------------------------------------------------

    def validate_original(
        self,
        original_row,
    ):

        setup = setup_from_research_row(
            original_row
        )

        if setup.setup_type != ORIGINAL_ARM:

            raise StatisticalSetupError(
                "Expected ORIGINAL_CONTROL."
            )

        return setup

    # --------------------------------------------------------
    # Statistical setup validation
    # --------------------------------------------------------

    def validate_statistical(
        self,
        statistical_row,
    ):

        setup = setup_from_research_row(
            statistical_row
        )

        if setup.setup_type != STATISTICAL_ARM:

            raise StatisticalSetupError(
                "Expected STATISTICAL_SETUP."
            )

        return setup

    # --------------------------------------------------------
    # Historical paired setup analysis
    # --------------------------------------------------------

    def analyze_research_pair(
        self,
        original_row,
        statistical_row,
    ):

        original = self.validate_original(
            original_row
        )

        statistical = self.validate_statistical(
            statistical_row
        )

        return compare_trade_setups(
            original,
            statistical,
        )

    # --------------------------------------------------------
    # Fresh statistical candidate generation
    # --------------------------------------------------------

    def generate_setup(
        self,
        original_setup,
        market_context,
    ):

        """
        Reserved for the original frozen
        statistical candidate-selection policy.

        No substitute parameters are used.
        """

        if not isinstance(
            original_setup,
            TradeSetup,
        ):

            raise StatisticalSetupError(
                "Expected validated original setup."
            )

        if original_setup.setup_type != ORIGINAL_ARM:

            raise StatisticalSetupError(
                "Expected original control."
            )

        if not isinstance(
            market_context,
            Mapping,
        ):

            raise StatisticalSetupError(
                "Expected market context mapping."
            )

        raise StatisticalPolicyUnavailable(
            "Fresh statistical candidate generation "
            "is blocked until the original policy "
            "formulas and numerical parity are verified."
        )

    # --------------------------------------------------------
    # Integrated engine interface
    # --------------------------------------------------------


    def reconstruct_historical_selection(self, project_root, trusted_local_models=False):
        """Explicit historical replay; never a live signal or automatic startup."""
        from pathlib import Path
        import hashlib
        import runpy

        if trusted_local_models is not True:
            raise StatisticalPolicyUnavailable("Explicit trust in local research files required.")
        self.historical_selection_verified = False
        script = Path(project_root).resolve() / "original_statistical_selection_test.py"
        expected = "b3e5bb6e6fbb6faa66a7650652c3268c59bdd0ae424b309c0dcc41ea25d37099"
        if hashlib.sha256(script.read_bytes()).hexdigest() != expected:
            raise StatisticalPolicyUnavailable("Use the exact successful Step 9G.6 revision 3 script.")
        result = runpy.run_path(str(script), run_name="__main__")
        if len(result["CHECKS"]) != 100 or not all(x["Passed"] for x in result["CHECKS"]):
            raise StatisticalSetupError("Historical replay checks failed.")
        frame = result["RECONSTRUCTED"]
        records = []
        for (fold, signal), group in frame.groupby(["Fold", "Signal_ID"]):
            if len(group) != 3 or set(group["Arm"]) != {"ORIGINAL_CONTROL", "STATISTICAL_SETUP", "GRU_ASSISTED_SETUP"}:
                raise StatisticalSetupError("Unexpected historical arm population.")
            setups = {}
            for _, row in group.iterrows():
                arm = row["Arm"]
                data = row.to_dict()
                # Disabled cover is represented as zero distances in research.
                if not bool(data["Cover_Enabled"]):
                    data["Cover_Activation_Points"] = None
                    data["Cover_Lock_Points"] = None
                # GRU-assisted arm uses identical geometry validation.
                data["Arm"] = ORIGINAL_ARM if arm == ORIGINAL_ARM else STATISTICAL_ARM
                setup = setup_from_research_row(data)
                setups[arm] = setup
            for arm in (STATISTICAL_ARM, "GRU_ASSISTED_SETUP"):
                comparison = compare_trade_setups(setups[ORIGINAL_ARM], setups[arm])
                comparison["statistical"]["setup_type"] = arm
                records.append({"fold": int(fold), "arm": arm, "comparison": comparison})
        if len(records) != 646:
            raise StatisticalSetupError("Unexpected historical comparison count.")
        self.historical_selection_verified = True
        return {"historical_selection_verified": True, "selected_setups": len(frame),
                "paired_comparisons": len(records), "comparisons": records,
                "fresh_candidate_generation_available": False, "production_ready": False,
                "official_decision_generated": False}

    def get_status(self):

        return {
            "module_version": self.module_version,

            "setup_validation_available": True,

            "historical_pair_analysis_available": True,

            "historical_selection_verified": getattr(self, "historical_selection_verified", False),
            "original_policy_parity_verified": False,

            "fresh_candidate_generation_available": False,

            "original_strategies_modified": False,

            "new_training_performed": False,

            "additional_no_trade_filter": False,

            "direction_override_applied": False,

            "automatic_trading": False,

            "production_ready": False,
        }


# ============================================================
# 13. SYNTHETIC TEST ROW CONSTRUCTION
# ============================================================

def create_test_row(
    direction,
    setup_type,
    strategy="CONTINUATION",
):

    """
    Synthetic fixtures for geometry testing only.

    These prices are not original policy parameters.
    """

    direction = validate_direction(
        direction
    )

    if direction == "BUY":

        if setup_type == ORIGINAL_ARM:

            entry = 77500.0

            stop = 77250.0

            target = 78000.0

        else:

            entry = 77300.0

            stop = 77100.0

            target = 77800.0

    else:

        if setup_type == ORIGINAL_ARM:

            entry = 77500.0

            stop = 77750.0

            target = 77000.0

        else:

            entry = 77700.0

            stop = 77900.0

            target = 77200.0

    if setup_type == ORIGINAL_ARM:

        activation = None

        lock = None

    else:

        activation = 300.0

        lock = 80.0

    return {
        "Signal_ID": (
            f"SYNTHETIC_{strategy}_{direction}"
        ),

        "Decision_Time": (
            "2026-02-12 16:00:00+00:00"
        ),

        "Strategy": strategy,

        "Original_Direction": direction,

        "Partition": "TRAIN",

        "Arm": setup_type,

        "Candidate_Entry": entry,

        "Candidate_Stop": stop,

        "Candidate_Target": target,

        "Candidate_Risk_Points": abs(
            entry - stop
        ),

        "Candidate_Reward_Points": abs(
            target - entry
        ),

        "Cover_Activation_Points": activation,

        "Cover_Lock_Points": lock,
    }


# ============================================================
# 14. ERROR TEST HELPER
# ============================================================

def expect_error(
    function,
    exception_type,
):

    try:

        function()

    except exception_type:

        return True

    return False


# ============================================================
# 15. PRINT SETUP COMPARISON
# ============================================================

def print_comparison(comparison):

    original = comparison["original"]

    statistical = comparison["statistical"]

    fields = [
        "entry",
        "stop_loss",
        "target",
        "risk_points",
        "reward_points",
        "risk_reward",
        "cover_trigger",
        "cover_stop",
    ]

    rows = []

    for field in fields:

        rows.append({
            "Metric": field,

            "Original": original[field],

            "Statistical": statistical[field],
        })

    print()

    print(
        "Direction:",
        comparison["direction"],
    )

    print(
        "Strategy:",
        comparison["strategy"],
    )

    print(
        pd.DataFrame(rows).to_string(
            index=False
        )
    )

    print()

    print(
        "Entry improvement:",
        comparison["entry_improvement_points"],
    )

    print(
        "Risk reduction:",
        comparison["risk_reduction_points"],
    )

    print(
        "Risk reduction percent:",
        comparison["risk_reduction_percent"],
    )

    print(
        "Reward difference:",
        comparison["reward_difference_points"],
    )

    print(
        "Risk reward difference:",
        comparison["risk_reward_difference"],
    )


# ============================================================
# 16. COMPLETE SELF-TEST
# ============================================================

def run_self_test():

    print("=" * 75)

    print(
        "BTCUSD V3 — STATISTICAL SETUP SELF-TEST"
    )

    print(
        "Module version:",
        MODULE_VERSION,
    )

    print("=" * 75)

    engine = StatisticalSetupEngine()

    checks = {}

    comparisons = {}

    # --------------------------------------------------------
    # BUY and SELL setup validation
    # --------------------------------------------------------

    for direction in VALID_DIRECTIONS:

        original_row = create_test_row(
            direction,
            ORIGINAL_ARM,
        )

        statistical_row = create_test_row(
            direction,
            STATISTICAL_ARM,
        )

        original = engine.validate_original(
            original_row
        )

        statistical = engine.validate_statistical(
            statistical_row
        )

        comparison = engine.analyze_research_pair(
            original_row,
            statistical_row,
        )

        comparisons[direction] = comparison

        checks[
            f"{direction}: original risk"
        ] = np.isclose(
            original.risk_points,
            250.0,
        )

        checks[
            f"{direction}: statistical risk"
        ] = np.isclose(
            statistical.risk_points,
            200.0,
        )

        checks[
            f"{direction}: original reward"
        ] = np.isclose(
            original.reward_points,
            500.0,
        )

        checks[
            f"{direction}: statistical reward"
        ] = np.isclose(
            statistical.reward_points,
            500.0,
        )

        checks[
            f"{direction}: original risk reward"
        ] = np.isclose(
            original.risk_reward,
            2.0,
        )

        checks[
            f"{direction}: statistical risk reward"
        ] = np.isclose(
            statistical.risk_reward,
            2.5,
        )

        checks[
            f"{direction}: opportunity preserved"
        ] = validate_opportunity_pair(
            original,
            statistical,
        )

        checks[
            f"{direction}: risk cap preserved"
        ] = validate_original_risk_cap(
            original,
            statistical,
        )

        checks[
            f"{direction}: entry improvement"
        ] = np.isclose(
            comparison[
                "entry_improvement_points"
            ],
            200.0,
        )

        checks[
            f"{direction}: risk reduction"
        ] = np.isclose(
            comparison[
                "risk_reduction_points"
            ],
            50.0,
        )

        expected_trigger = (
            77600.0
            if direction == "BUY"
            else 77400.0
        )

        expected_stop = (
            77380.0
            if direction == "BUY"
            else 77620.0
        )

        checks[
            f"{direction}: cover trigger"
        ] = np.isclose(
            statistical.cover_trigger,
            expected_trigger,
        )

        checks[
            f"{direction}: protected stop"
        ] = np.isclose(
            statistical.cover_stop,
            expected_stop,
        )

        checks[
            f"{direction}: no original cover"
        ] = (
            original.cover_trigger is None
            and original.cover_stop is None
        )

    # --------------------------------------------------------
    # Five original strategy identities
    # --------------------------------------------------------

    for strategy in VALID_STRATEGIES:

        original_row = create_test_row(
            "BUY",
            ORIGINAL_ARM,
            strategy,
        )

        statistical_row = create_test_row(
            "BUY",
            STATISTICAL_ARM,
            strategy,
        )

        comparison = engine.analyze_research_pair(
            original_row,
            statistical_row,
        )

        checks[
            f"Strategy preserved: {strategy}"
        ] = (
            comparison["strategy"] == strategy
        )

    # --------------------------------------------------------
    # Invalid price geometry
    # --------------------------------------------------------

    checks["Invalid BUY geometry rejected"] = (
        expect_error(
            lambda: calculate_risk_reward(
                "BUY",
                77500,
                78000,
                77000,
            ),
            StatisticalSetupError,
        )
    )

    checks["Invalid SELL geometry rejected"] = (
        expect_error(
            lambda: calculate_risk_reward(
                "SELL",
                77500,
                77000,
                78000,
            ),
            StatisticalSetupError,
        )
    )

    checks["Zero risk rejected"] = (
        expect_error(
            lambda: calculate_risk_reward(
                "BUY",
                77500,
                77500,
                78000,
            ),
            StatisticalSetupError,
        )
    )

    checks["Non-finite price rejected"] = (
        expect_error(
            lambda: calculate_risk_reward(
                "BUY",
                np.nan,
                77250,
                78000,
            ),
            StatisticalSetupError,
        )
    )

    # --------------------------------------------------------
    # Invalid cover configuration
    # --------------------------------------------------------

    checks["Invalid cover lock rejected"] = (
        expect_error(
            lambda: calculate_cover_prices(
                "BUY",
                77500,
                78000,
                300,
                400,
            ),
            StatisticalSetupError,
        )
    )

    checks["Incomplete cover rejected"] = (
        expect_error(
            lambda: calculate_cover_prices(
                "BUY",
                77500,
                78000,
                300,
                None,
            ),
            StatisticalSetupError,
        )
    )

    # --------------------------------------------------------
    # Opportunity identity protection
    # --------------------------------------------------------

    original_row = create_test_row(
        "BUY",
        ORIGINAL_ARM,
    )

    statistical_row = create_test_row(
        "BUY",
        STATISTICAL_ARM,
    )

    original = engine.validate_original(
        original_row
    )

    changed_signal = dict(
        statistical_row
    )

    changed_signal["Signal_ID"] = (
        "DIFFERENT_SIGNAL"
    )

    checks["Changed signal rejected"] = (
        expect_error(
            lambda: engine.analyze_research_pair(
                original_row,
                changed_signal,
            ),
            StatisticalSetupError,
        )
    )

    changed_strategy = dict(
        statistical_row
    )

    changed_strategy["Strategy"] = (
        "REVERSAL"
    )

    checks["Changed strategy rejected"] = (
        expect_error(
            lambda: engine.analyze_research_pair(
                original_row,
                changed_strategy,
            ),
            StatisticalSetupError,
        )
    )

    changed_direction = create_test_row(
        "SELL",
        STATISTICAL_ARM,
    )

    changed_direction["Signal_ID"] = (
        original_row["Signal_ID"]
    )

    checks["Changed direction rejected"] = (
        expect_error(
            lambda: engine.analyze_research_pair(
                original_row,
                changed_direction,
            ),
            StatisticalSetupError,
        )
    )

    changed_time = dict(
        statistical_row
    )

    changed_time["Decision_Time"] = (
        "2026-02-12 17:00:00+00:00"
    )

    checks["Changed decision time rejected"] = (
        expect_error(
            lambda: engine.analyze_research_pair(
                original_row,
                changed_time,
            ),
            StatisticalSetupError,
        )
    )

    # --------------------------------------------------------
    # Risk cap protection
    # --------------------------------------------------------

    excessive_risk = dict(
        statistical_row
    )

    excessive_risk["Candidate_Stop"] = (
        76900.0
    )

    excessive_risk["Candidate_Risk_Points"] = (
        400.0
    )

    checks["Excessive risk rejected"] = (
        expect_error(
            lambda: engine.analyze_research_pair(
                original_row,
                excessive_risk,
            ),
            StatisticalSetupError,
        )
    )

    # --------------------------------------------------------
    # Historical parity validation
    # --------------------------------------------------------

    incorrect_risk = dict(
        statistical_row
    )

    incorrect_risk["Candidate_Risk_Points"] = (
        999.0
    )

    checks["Incorrect historical risk rejected"] = (
        expect_error(
            lambda: engine.validate_statistical(
                incorrect_risk
            ),
            StatisticalSetupError,
        )
    )

    # --------------------------------------------------------
    # Protected partition safety
    # --------------------------------------------------------

    protected_row = dict(
        statistical_row
    )

    protected_row["Partition"] = (
        "SEALED"
    )

    checks["Protected partition rejected"] = (
        expect_error(
            lambda: engine.validate_statistical(
                protected_row
            ),
            StatisticalSetupError,
        )
    )

    # --------------------------------------------------------
    # Fresh policy generation safety
    # --------------------------------------------------------

    checks["Unverified policy generation blocked"] = (
        expect_error(
            lambda: engine.generate_setup(
                original,
                {},
            ),
            StatisticalPolicyUnavailable,
        )
    )

    status = engine.get_status()

    checks["No additional NO_TRADE filter"] = (
        not status[
            "additional_no_trade_filter"
        ]
    )

    checks["No direction override"] = (
        not status[
            "direction_override_applied"
        ]
    )

    checks["No automatic trading"] = (
        not status[
            "automatic_trading"
        ]
    )

    checks["Production inference blocked"] = (
        not status[
            "production_ready"
        ]
    )

    # --------------------------------------------------------
    # Print synthetic comparisons
    # --------------------------------------------------------

    print()

    print("--- SYNTHETIC BUY COMPARISON ---")

    print_comparison(
        comparisons["BUY"]
    )

    print()

    print("--- SYNTHETIC SELL COMPARISON ---")

    print_comparison(
        comparisons["SELL"]
    )

    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    print()

    print("--- VALIDATION CHECKS ---")

    for name, passed in checks.items():

        result = (
            "PASS"
            if passed
            else "FAIL"
        )

        print(
            f"[{result}] {name}"
        )

    passed_count = sum(
        bool(value)
        for value in checks.values()
    )

    print()

    print("-" * 75)

    print(
        f"Validation checks: "
        f"{passed_count}/{len(checks)}"
    )

    print("Original strategy identities: 5")

    print("BUY setup validation: TESTED")

    print("SELL setup validation: TESTED")

    print("Risk cap validation: TESTED")

    print("Cover geometry validation: TESTED")

    print("New training performed: NO")

    print("New statistical calibration: NO")

    print("Additional NO_TRADE filters: NO")

    print("Direction override applied: NO")

    print("Protected research partitions loaded: NO")

    print("Original policy parity: PENDING")

    print("Fresh candidate generation: BLOCKED")

    print("Production inference authorized: NO")

    print("Automatic trading: NO")

    if not all(checks.values()):

        raise StatisticalSetupError(
            "STATISTICAL SETUP SELF-TEST FAILED."
        )

    print()

    print(
        "STATISTICAL SETUP SELF-TEST: PASSED"
    )

    print("=" * 75)

    return {
        "engine": engine,

        "comparisons": comparisons,

        "checks": checks,

        "status": status,
    }


# ============================================================
# 17. DIRECT EXECUTION
# ============================================================

if __name__ == "__main__":

    run_self_test()
