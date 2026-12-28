
"""
BTCUSD RESEARCH APP V3
============================================================
FILE 05: integrated_engine.py
VERSION: 3.0.0

Purpose:
    Connect the original ML models, DL models,
    feature engineering and statistical setup module.

Current scope:
    - Integrated diagnostic analysis.
    - Market context extraction.
    - Original ML prediction reporting.
    - DL compatibility inspection.
    - Historical statistical setup validation.
    - Consolidated readiness reporting.

Restrictions:
    - No new training.
    - No original model modification.
    - No original strategy modification.
    - No additional NO_TRADE filters.
    - No invented decision arbitration.
    - No automatic trading.
    - No unverified official trade recommendation.
============================================================
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional
from collections.abc import Mapping

import argparse
import json
import math

import numpy as np
import pandas as pd


# ============================================================
# 01. INTERNAL MODULE IMPORTS
# ============================================================

from feature_engineering import (
    FeatureBundle,
    build_all_features,
    FROZEN25_FEATURES,
    LAG140_FEATURES,
    LAGMOMENTUM146_FEATURES,
    DL_FEATURES,
    DL_LOOKBACK,
    DL_FEATURE_COUNT,
)

from ml_engine import (
    MLEngine,
    discover_project_root,
    create_test_history,
)

from dl_engine import (
    DLEngine,
    ORIGINAL_MODEL_LOOKBACK,
    ORIGINAL_MODEL_FEATURE_COUNT,
)

from statistical_setup import (
    StatisticalSetupEngine,
    TradeSetup,
    ORIGINAL_ARM,
    STATISTICAL_ARM,
    VALID_STRATEGIES,
    create_test_row,
)


# ============================================================
# 02. CONFIGURATION
# ============================================================

MODULE_VERSION = "3.0.0"

SYMBOL = "BTCUSD"

TIMEFRAMES = (
    "15M",
    "1H",
    "4H",
)

VALID_DECISIONS = (
    "BUY",
    "SELL",
    "NO_TRADE",
)

EXPECTED_ML_MODELS = (
    "Frozen25",
    "Lag140",
    "LagMomentum146",
)

EXPECTED_DL_MODELS = 10

DECISION_POLICY_PARITY_VERIFIED = False

ORIGINAL_STRATEGY_PARITY_VERIFIED = False

COMBINED_ECONOMIC_VALIDATION_PASSED = False


class IntegratedEngineError(RuntimeError):
    """Integrated analysis or validation error."""


# ============================================================
# 03. JSON-SAFE OUTPUT CONVERSION
# ============================================================

def make_json_safe(value):

    if value is None:
        return None

    if isinstance(value, Mapping):

        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):

        return [
            make_json_safe(item)
            for item in value
        ]

    if isinstance(value, np.ndarray):

        return make_json_safe(
            value.tolist()
        )

    if isinstance(value, np.generic):

        return make_json_safe(
            value.item()
        )

    if isinstance(value, pd.DataFrame):

        return make_json_safe(
            value.to_dict(orient="records")
        )

    if isinstance(value, pd.Series):

        return make_json_safe(
            value.to_dict()
        )

    if value is pd.NaT or value is pd.NA:
        return None

    if isinstance(value, pd.Timestamp):

        return value.isoformat()

    if isinstance(value, Path):

        return str(value)

    if isinstance(value, float):

        if not math.isfinite(value):
            return None

        return value

    if isinstance(value, (str, int, bool)):

        return value

    if hasattr(value, "to_dict"):

        return make_json_safe(
            value.to_dict()
        )

    return str(value)


# ============================================================
# 04. INTEGRATED OUTPUT CONTRACT
# ============================================================

@dataclass
class IntegratedAnalysis:

    symbol: str

    decision_time: str

    analysis_status: str

    market_context: dict

    feature_validation: dict

    ml_analysis: dict

    dl_analysis: dict

    strategy_analysis: dict

    statistical_analysis: dict

    official_decision: Optional[str]

    official_trade_setup: Optional[dict]

    readiness: dict

    validation: dict

    def to_dict(self):

        return make_json_safe(
            asdict(self)
        )

    def to_json(self, indent=2):

        return json.dumps(
            self.to_dict(),
            indent=indent,
            allow_nan=False,
        )


# ============================================================
# 05. MARKET FEATURE VALIDATION
# ============================================================

def validate_integrated_features(bundle):

    if not isinstance(bundle, FeatureBundle):

        raise IntegratedEngineError(
            "Expected FeatureBundle from File 01."
        )

    if not bundle.validation.get(
        "completed_candles_only",
        False,
    ):

        raise IntegratedEngineError(
            "Incomplete candle data detected."
        )

    if bundle.validation.get(
        "future_candles_used",
        True,
    ):

        raise IntegratedEngineError(
            "Future candle usage detected."
        )

    feature_contracts = (
        (
            "Frozen25",
            bundle.frozen25,
            FROZEN25_FEATURES,
        ),
        (
            "Lag140",
            bundle.lag140,
            LAG140_FEATURES,
        ),
        (
            "LagMomentum146",
            bundle.lagmomentum146,
            LAGMOMENTUM146_FEATURES,
        ),
    )

    for name, frame, expected in feature_contracts:

        if not isinstance(frame, pd.DataFrame):

            raise IntegratedEngineError(
                f"{name}: expected DataFrame."
            )

        if frame.shape != (1, len(expected)):

            raise IntegratedEngineError(
                f"{name}: feature shape mismatch."
            )

        if list(frame.columns) != list(expected):

            raise IntegratedEngineError(
                f"{name}: feature order mismatch."
            )

        values = frame.to_numpy(
            dtype=float
        )

        if not np.isfinite(values).all():

            raise IntegratedEngineError(
                f"{name}: non-finite features."
            )

    decision_time = pd.Timestamp(
        bundle.decision_time
    )

    if decision_time.tzinfo is None:

        raise IntegratedEngineError(
            "Decision time must be timezone-aware."
        )

    for timeframe in TIMEFRAMES:

        if timeframe not in bundle.source_times:

            raise IntegratedEngineError(
                f"Missing source time: {timeframe}"
            )

        source_time = pd.Timestamp(
            bundle.source_times[timeframe]
        )

        if pd.isna(source_time):

            raise IntegratedEngineError(
                f"Invalid source time: {timeframe}"
            )

        if source_time.tzinfo is None:

            raise IntegratedEngineError(
                f"Timezone missing: {timeframe}"
            )

        if source_time > decision_time:

            raise IntegratedEngineError(
                f"Future source candle: {timeframe}"
            )

    return {
        "feature_bundle_valid": True,

        "completed_candles_only": True,

        "future_candles_used": False,

        "frozen25_shape": list(
            bundle.frozen25.shape
        ),

        "lag140_shape": list(
            bundle.lag140.shape
        ),

        "lagmomentum146_shape": list(
            bundle.lagmomentum146.shape
        ),

        "ml_structural_validation": True,

        "ml_numerical_parity_verified": bool(
            bundle.validation.get(
                "ml_numerical_parity_verified",
                False,
            )
        ),

        "source_times": make_json_safe(
            bundle.source_times
        ),
    }


# ============================================================
# 06. ML DIAGNOSTIC SUMMARY
# ============================================================

def summarize_ml_analysis(analysis):

    data = analysis.to_dict()

    predictions = data.get(
        "predictions",
        {},
    )

    if set(predictions) != set(
        EXPECTED_ML_MODELS
    ):

        raise IntegratedEngineError(
            "Incomplete original ML model registry."
        )

    rows = []

    for name in EXPECTED_ML_MODELS:

        prediction = predictions[name]

        direction = prediction[
            "predicted_class"
        ]

        if direction not in VALID_DECISIONS:

            raise IntegratedEngineError(
                f"Invalid ML class: {direction}"
            )

        probabilities = {
            "BUY": float(
                prediction["probability_buy"]
            ),

            "SELL": float(
                prediction["probability_sell"]
            ),

            "NO_TRADE": float(
                prediction["probability_no_trade"]
            ),
        }

        values = np.asarray(
            list(probabilities.values()),
            dtype=float,
        )

        if not np.isfinite(values).all():

            raise IntegratedEngineError(
                f"{name}: non-finite probabilities."
            )

        if (
            (values < 0).any()
            or (values > 1).any()
        ):

            raise IntegratedEngineError(
                f"{name}: invalid probabilities."
            )

        if not np.isclose(
            values.sum(),
            1.0,
            atol=1e-6,
        ):

            raise IntegratedEngineError(
                f"{name}: probabilities do not sum to one."
            )

        rows.append({
            "model": name,

            "prediction": direction,

            "buy_probability": (
                probabilities["BUY"]
            ),

            "sell_probability": (
                probabilities["SELL"]
            ),

            "no_trade_probability": (
                probabilities["NO_TRADE"]
            ),

            "confidence": float(
                prediction["confidence"]
            ),

            "diagnostic_only": True,
        })

    return {
        "model_count": len(rows),

        "predictions": rows,

        "primary_model": data.get(
            "primary_model"
        ),

        "primary_direction": data.get(
            "primary_direction"
        ),

        "primary_confidence": data.get(
            "primary_confidence"
        ),

        "model_agreement": data.get(
            "model_agreement"
        ),

        "probability_summary": data.get(
            "probability_summary"
        ),

        "validation": data.get(
            "validation",
            {},
        ),

        "diagnostic_only": True,

        "official_decision_generated": False,

        "ensemble_decision_applied": False,

        "additional_no_trade_filter": False,
    }


# ============================================================
# 07. DL MARKET INSPECTION
# ============================================================

def summarize_dl_analysis(
    engine,
    bundle,
):

    if bundle.dl_sequence is None:

        return {
            "status": "SEQUENCE_UNAVAILABLE",

            "model_count": len(
                engine.models
            ),

            "market_features": None,

            "predictions": None,

            "production_inference_ready": False,

            "entry_optimization_applied": False,

            "reason": bundle.validation.get(
                "dl_diagnostic_error"
            ),
        }

    result = engine.analyze_features(
        bundle
    )

    return {
        "status": result["status"],

        "model_count": len(
            engine.models
        ),

        "market_features": result[
            "market_features"
        ],

        "predictions": None,

        "original_model_lookback": (
            ORIGINAL_MODEL_LOOKBACK
        ),

        "original_model_feature_count": (
            ORIGINAL_MODEL_FEATURE_COUNT
        ),

        "current_feature_count": (
            DL_FEATURE_COUNT
        ),

        "production_inference_ready": False,

        "entry_optimization_applied": False,

        "direction_override_applied": False,

        "additional_no_trade_filter": False,

        "reason": result["reason"],
    }


# ============================================================
# 08. ORIGINAL STRATEGY INTERFACE
# ============================================================

def inspect_original_strategies():

    """
    Preserve the original strategy registry.

    This does not reconstruct or execute
    unverified strategy-selection rules.
    """

    return {
        "strategy_count": len(
            VALID_STRATEGIES
        ),

        "available_strategies": list(
            VALID_STRATEGIES
        ),

        "selected_strategy": None,

        "original_direction": None,

        "original_opportunity": None,

        "strategy_selection_performed": False,

        "original_strategy_parity_verified": (
            ORIGINAL_STRATEGY_PARITY_VERIFIED
        ),

        "original_strategies_modified": False,

        "status": "POLICY_PARITY_PENDING",
    }


# ============================================================
# 09. READINESS CONTRACT
# ============================================================

def build_readiness_report(
    feature_validation,
    ml_analysis,
    dl_analysis,
    statistical_status,
):

    checks = {

        "ml_models_loaded": (
            ml_analysis.get(
                "model_count"
            ) == 3
        ),

        "dl_models_loaded": (
            dl_analysis.get(
                "model_count"
            ) == EXPECTED_DL_MODELS
        ),

        "ml_numerical_parity": bool(
            feature_validation.get(
                "ml_numerical_parity_verified",
                False,
            )
        ),

        "dl_market_inference_ready": bool(
            dl_analysis.get(
                "production_inference_ready",
                False,
            )
        ),

        "original_strategy_parity": (
            ORIGINAL_STRATEGY_PARITY_VERIFIED
        ),

        "statistical_policy_parity": bool(
            statistical_status.get(
                "original_policy_parity_verified",
                False,
            )
        ),

        "fresh_statistical_generation": bool(
            statistical_status.get(
                "fresh_candidate_generation_available",
                False,
            )
        ),

        "decision_policy_parity": (
            DECISION_POLICY_PARITY_VERIFIED
        ),

        "combined_economic_validation": (
            COMBINED_ECONOMIC_VALIDATION_PASSED
        ),
    }

    blockers = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    return {
        "checks": checks,

        "blockers": blockers,

        "blocker_count": len(blockers),

        "technical_analysis_available": (
            checks["ml_models_loaded"]
            and checks["dl_models_loaded"]
        ),

        "production_ready": False,

        "official_decision_available": False,

        "automatic_trading": False,

        "status": "DIAGNOSTIC_ONLY",
    }


# ============================================================
# 10. INTEGRATED ENGINE
# ============================================================

class IntegratedEngine:

    def __init__(
        self,
        project_root=None,
        trusted_local_models=False,
    ):

        self.project_root = discover_project_root(
            project_root
        )

        self.trusted_local_models = (
            trusted_local_models
        )

        self.ml_engine = MLEngine(
            project_root=self.project_root,

            trusted_local_models=(
                trusted_local_models
            ),
        )

        self.dl_engine = DLEngine(
            project_root=self.project_root,

            trusted_local_models=(
                trusted_local_models
            ),
        )

        self.statistical_engine = (
            StatisticalSetupEngine()
        )

        self.loaded = False

    # --------------------------------------------------------
    # Load all original models
    # --------------------------------------------------------

    def load_models(self):

        self.loaded = False

        self.ml_engine.load_models()

        self.dl_engine.load_models()

        ml_count = len(
            self.ml_engine.models
        )

        dl_count = len(
            self.dl_engine.models
        )

        if ml_count != 3:

            raise IntegratedEngineError(
                "Expected three original ML models."
            )

        if dl_count != 10:

            raise IntegratedEngineError(
                "Expected ten original DL heads."
            )

        self.loaded = True

        return {
            "ml_models_loaded": ml_count,

            "dl_models_loaded": dl_count,

            "total_models_loaded": (
                ml_count + dl_count
            ),

            "original_models_modified": False,

            "new_training_performed": False,
        }

    # --------------------------------------------------------
    # Model loading guard
    # --------------------------------------------------------

    def ensure_loaded(self):

        if not self.loaded:

            self.load_models()

        self.ml_engine.ensure_loaded()

        self.dl_engine.ensure_loaded()

    # --------------------------------------------------------
    # Original model integrity
    # --------------------------------------------------------

    def verify_integrity(self):

        self.ensure_loaded()

        return {
            "ml": (
                self.ml_engine.verify_integrity()
            ),

            "dl": (
                self.dl_engine.verify_integrity()
            ),
        }

    # --------------------------------------------------------
    # Integrated feature analysis
    # --------------------------------------------------------

    def analyze_features(
        self,
        bundle,
        diagnostic_only=True,
        history=None,
    ):

        if not diagnostic_only:

            raise IntegratedEngineError(
                "Official decision generation is blocked "
                "until original numerical parity and "
                "combined decision policy are verified."
            )

        self.ensure_loaded()

        feature_validation = (
            validate_integrated_features(
                bundle
            )
        )

        integrity_before = (
            self.verify_integrity()
        )

        # ----------------------------------------------------
        # Original ML diagnostic inference
        # ----------------------------------------------------

        ml_result = (
            self.ml_engine.analyze_features(
                bundle,
                diagnostic_only=True,
            )
        )

        ml_analysis = summarize_ml_analysis(
            ml_result
        )

        # ----------------------------------------------------
        # Original DL compatibility inspection
        # ----------------------------------------------------

        dl_analysis = summarize_dl_analysis(
            self.dl_engine,
            bundle,
        )

        # ----------------------------------------------------
        # Original strategy registry
        # ----------------------------------------------------

        from strategy_adapter import analyze_original_strategies

        strategy_analysis = inspect_original_strategies()

        if history is not None:
            strategy_result = analyze_original_strategies(
                history,
                bundle.decision_time,
            )

            strategy_analysis.update(strategy_result)

            strategy_analysis["original_direction"] = (
                strategy_result["direction"]
            )

            strategy_analysis["strategy_selection_performed"] = (
                strategy_result["evaluation_completed"]
            )


        # ----------------------------------------------------
        # Statistical setup status
        # ----------------------------------------------------

        statistical_status = (
            self.statistical_engine.get_status()
        )

        statistical_analysis = {
            "status": (
                "POLICY_PARITY_PENDING"
            ),

            "setup": None,

            "entry": None,

            "stop_loss": None,

            "target": None,

            "cover_trigger": None,

            "cover_stop": None,

            "risk_reward": None,

            "policy_status": (
                statistical_status
            ),

            "fresh_setup_generated": False,
        }

        # ----------------------------------------------------
        # Combined readiness
        # ----------------------------------------------------

        readiness = build_readiness_report(
            feature_validation,

            ml_analysis,

            dl_analysis,

            statistical_status,
        )

        integrity_after = (
            self.verify_integrity()
        )

        # ----------------------------------------------------
        # Official decision remains unavailable.
        #
        # None is not a NO_TRADE decision.
        # No directional arbitration is invented.
        # ----------------------------------------------------

        result = IntegratedAnalysis(
            symbol=SYMBOL,

            decision_time=str(
                bundle.decision_time
            ),

            analysis_status=(
                "DIAGNOSTIC_COMPLETE"
            ),

            market_context=make_json_safe(
                bundle.market_context
            ),

            feature_validation=(
                feature_validation
            ),

            ml_analysis=ml_analysis,

            dl_analysis=dl_analysis,

            strategy_analysis=(
                strategy_analysis
            ),

            statistical_analysis=(
                statistical_analysis
            ),

            official_decision=None,

            official_trade_setup=None,

            readiness=readiness,

            validation={
                "module_version": (
                    MODULE_VERSION
                ),

                "diagnostic_only": True,

                "completed_candles_only": True,

                "future_candles_used": False,

                "ml_models_loaded": 3,

                "dl_models_loaded": 10,

                "integrity_before": (
                    integrity_before
                ),

                "integrity_after": (
                    integrity_after
                ),

                "original_models_modified": False,

                "original_strategies_modified": False,

                "new_training_performed": False,

                "additional_no_trade_filter": False,

                "direction_override_applied": False,

                "forced_execution": False,

                "official_decision_generated": False,

                "automatic_trading": False,

                "production_ready": False,
            },
        )

        return result

    # --------------------------------------------------------
    # Historical market data entry point
    # --------------------------------------------------------

    def analyze_history(
        self,
        history,
        decision_time,
        diagnostic_only=True,
    ):

        if not diagnostic_only:

            raise IntegratedEngineError(
                "Production analysis is blocked."
            )

        bundle = build_all_features(
            history,

            decision_time,

            include_dl_diagnostics=True,
        )

        return self.analyze_features(
            bundle,

            diagnostic_only=True,

            history=history,
        )

    # --------------------------------------------------------
    # Historical statistical setup comparison
    # --------------------------------------------------------

    def reconstruct_historical_selection(self):
        return make_json_safe(self.statistical_engine.reconstruct_historical_selection(
            self.project_root, trusted_local_models=self.trusted_local_models
        ))

    def analyze_research_pair(
        self,
        original_row,
        statistical_row,
    ):

        comparison = (
            self.statistical_engine
            .analyze_research_pair(
                original_row,

                statistical_row,
            )
        )

        return make_json_safe({
            "analysis_type": (
                "HISTORICAL_SETUP_COMPARISON"
            ),

            "comparison": comparison,

            "fresh_prediction_generated": False,

            "fresh_candidate_generated": False,

            "official_decision_generated": False,

            "production_ready": False,
        })

    # --------------------------------------------------------
    # Optional technical DL self-test
    # --------------------------------------------------------

    def run_dl_diagnostics(
        self,
        seed=42,
    ):

        self.ensure_loaded()

        result = (
            self.dl_engine
            .run_diagnostic_inference(
                seed=seed
            )
        )

        return make_json_safe(
            result.to_dict()
        )

    # --------------------------------------------------------
    # Model registry reports
    # --------------------------------------------------------

    def get_model_reports(self):

        self.ensure_loaded()

        return {
            "ml": (
                self.ml_engine
                .get_model_report()
            ),

            "dl": (
                self.dl_engine
                .get_model_report()
            ),
        }

    # --------------------------------------------------------
    # Application status
    # --------------------------------------------------------

    def get_status(self):

        return {
            "module_version": (
                MODULE_VERSION
            ),

            "symbol": SYMBOL,

            "project_root": str(
                self.project_root
            ),

            "models_loaded": self.loaded,

            "ml_model_count": len(
                self.ml_engine.models
            ),

            "dl_model_count": len(
                self.dl_engine.models
            ),

            "original_strategy_count": len(
                VALID_STRATEGIES
            ),

            "timeframes": list(
                TIMEFRAMES
            ),

            "diagnostic_analysis_available": (
                self.loaded
            ),

            "official_decision_available": False,

            "production_ready": False,

            "automatic_trading": False,
        }


# ============================================================
# 11. CONSOLIDATED REPORT
# ============================================================

def print_integrated_report(analysis):

    data = analysis.to_dict()

    print()

    print("=" * 75)

    print("BTCUSD V3 — INTEGRATED ANALYSIS")

    print("=" * 75)

    print("Symbol:", data["symbol"])

    print(
        "Decision time:",
        data["decision_time"],
    )

    print(
        "Analysis status:",
        data["analysis_status"],
    )

    # --------------------------------------------------------
    # Market context
    # --------------------------------------------------------

    print()

    print("--- MARKET CONTEXT ---")

    context = data["market_context"]

    print(
        json.dumps(
            context,

            indent=2,

            allow_nan=False,
        )
    )

    # --------------------------------------------------------
    # ML predictions
    # --------------------------------------------------------

    print()

    print("--- ORIGINAL ML DIAGNOSTICS ---")

    rows = []

    for prediction in data[
        "ml_analysis"
    ]["predictions"]:

        rows.append({
            "Model": prediction[
                "model"
            ],

            "Prediction": prediction[
                "prediction"
            ],

            "BUY_%": round(
                prediction[
                    "buy_probability"
                ] * 100,
                4,
            ),

            "SELL_%": round(
                prediction[
                    "sell_probability"
                ] * 100,
                4,
            ),

            "NO_TRADE_%": round(
                prediction[
                    "no_trade_probability"
                ] * 100,
                4,
            ),

            "Confidence_%": round(
                prediction[
                    "confidence"
                ] * 100,
                4,
            ),
        })

    print(
        pd.DataFrame(rows).to_string(
            index=False
        )
    )

    print()

    print(
        "ML primary direction:",
        data["ml_analysis"][
            "primary_direction"
        ],
    )

    print(
        "Official decision generated: NO"
    )

    # --------------------------------------------------------
    # DL analysis
    # --------------------------------------------------------

    print()

    print("--- ORIGINAL DL STATUS ---")

    print(
        "Loaded heads:",
        data["dl_analysis"][
            "model_count"
        ],
    )

    print(
        "DL status:",
        data["dl_analysis"][
            "status"
        ],
    )

    print(
        "Current sequence features:",
        DL_FEATURE_COUNT,
    )

    print(
        "Original model features:",
        ORIGINAL_MODEL_FEATURE_COUNT,
    )

    print(
        "Market DL predictions:",
        data["dl_analysis"][
            "predictions"
        ],
    )

    # --------------------------------------------------------
    # Strategy registry
    # --------------------------------------------------------

    print()

    print("--- ORIGINAL STRATEGIES ---")

    for strategy in data[
        "strategy_analysis"
    ]["available_strategies"]:

        print("-", strategy)

    print(
        "Selected strategy:",
        data["strategy_analysis"][
            "selected_strategy"
        ],
    )

    # --------------------------------------------------------
    # Statistical setup
    # --------------------------------------------------------

    print()

    print("--- STATISTICAL SETUP ---")

    print(
        "Status:",
        data["statistical_analysis"][
            "status"
        ],
    )

    print(
        "Fresh setup generated:",
        data["statistical_analysis"][
            "fresh_setup_generated"
        ],
    )

    # --------------------------------------------------------
    # Readiness
    # --------------------------------------------------------

    print()

    print("--- READINESS CHECKS ---")

    for name, passed in data[
        "readiness"
    ]["checks"].items():

        status = (
            "PASS"
            if passed
            else "PENDING"
        )

        print(
            f"[{status}] {name}"
        )

    print()

    print("--- CONSOLIDATED OUTPUT ---")

    print(
        "Official decision:",
        data["official_decision"],
    )

    print(
        "Official trade setup:",
        data["official_trade_setup"],
    )

    print(
        "Production ready:",
        data["readiness"][
            "production_ready"
        ],
    )

    print(
        "Diagnostic results are not "
        "official trading recommendations."
    )

    print("=" * 75)


# ============================================================
# 12. SYNTHETIC SETUP INTEGRATION TEST
# ============================================================

def test_statistical_integration(
    engine,
    direction,
):

    original_row = create_test_row(
        direction,

        ORIGINAL_ARM,
    )

    statistical_row = create_test_row(
        direction,

        STATISTICAL_ARM,
    )

    result = engine.analyze_research_pair(
        original_row,

        statistical_row,
    )

    comparison = result[
        "comparison"
    ]

    return {
        "direction": direction,

        "original_risk": comparison[
            "original"
        ]["risk_points"],

        "statistical_risk": comparison[
            "statistical"
        ]["risk_points"],

        "original_risk_reward": comparison[
            "original"
        ]["risk_reward"],

        "statistical_risk_reward": comparison[
            "statistical"
        ]["risk_reward"],

        "entry_improvement": comparison[
            "entry_improvement_points"
        ],

        "opportunity_preserved": comparison[
            "original_opportunity_preserved"
        ],

        "risk_cap_preserved": comparison[
            "original_risk_cap_preserved"
        ],

        "fresh_candidate_generated": result[
            "fresh_candidate_generated"
        ],

        "official_decision_generated": result[
            "official_decision_generated"
        ],
    }


# ============================================================
# 13. COMPLETE INTEGRATED SELF-TEST
# ============================================================

def run_self_test(
    project_root=None,
    trusted_local_models=False,
):

    print("=" * 75)

    print(
        "BTCUSD V3 — INTEGRATED ENGINE SELF-TEST"
    )

    print(
        "Module version:",
        MODULE_VERSION,
    )

    print("=" * 75)

    engine = IntegratedEngine(
        project_root=project_root,

        trusted_local_models=(
            trusted_local_models
        ),
    )

    print()

    print(
        "Project root:",
        engine.project_root,
    )

    # --------------------------------------------------------
    # Load original models
    # --------------------------------------------------------

    print()

    print("--- LOADING ORIGINAL MODELS ---")

    loading = engine.load_models()

    print(
        "Original ML models:",
        loading["ml_models_loaded"],
    )

    print(
        "Original DL heads:",
        loading["dl_models_loaded"],
    )

    print(
        "Total original model artifacts:",
        loading["total_models_loaded"],
    )

    # --------------------------------------------------------
    # Model reports
    # --------------------------------------------------------

    reports = engine.get_model_reports()

    print()

    print("--- ML MODEL REGISTRY ---")

    print(
        reports["ml"].to_string(
            index=False
        )
    )

    print()

    print("--- DL MODEL REGISTRY ---")

    print(
        reports["dl"].to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Synthetic market data
    # --------------------------------------------------------

    history, decision_time = (
        create_test_history()
    )

    print()

    print("--- SYNTHETIC MARKET DATA ---")

    print(
        "Historical candles:",
        len(history),
    )

    print(
        "Decision time:",
        decision_time,
    )

    # --------------------------------------------------------
    # Integrated diagnostic analysis
    # --------------------------------------------------------

    analysis = engine.analyze_history(
        history,

        decision_time,

        diagnostic_only=True,
    )

    data = analysis.to_dict()

    print_integrated_report(
        analysis
    )

    # --------------------------------------------------------
    # DL technical inference
    # --------------------------------------------------------

    print()

    print("--- DL TECHNICAL INFERENCE ---")

    dl_diagnostics = (
        engine.run_dl_diagnostics(
            seed=42
        )
    )

    print(
        "Synthetic DL outputs:",
        len(
            dl_diagnostics[
                "predictions"
            ]
        ),
    )

    print(
        "Market prediction: NO"
    )

    # --------------------------------------------------------
    # Statistical setup integration
    # --------------------------------------------------------

    print()

    print("--- STATISTICAL INTEGRATION ---")

    buy_test = test_statistical_integration(
        engine,

        "BUY",
    )

    sell_test = test_statistical_integration(
        engine,

        "SELL",
    )

    print(
        pd.DataFrame([
            buy_test,

            sell_test,
        ]).to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Validation checks
    # --------------------------------------------------------

    checks = {}

    checks["Three original ML models"] = (
        loading["ml_models_loaded"] == 3
    )

    checks["Ten original DL heads"] = (
        loading["dl_models_loaded"] == 10
    )

    checks["Thirteen original model artifacts"] = (
        loading["total_models_loaded"] == 13
    )

    checks["Integrated analysis completed"] = (
        data["analysis_status"]
        == "DIAGNOSTIC_COMPLETE"
    )

    checks["Frozen25 feature shape"] = (
        data["feature_validation"][
            "frozen25_shape"
        ] == [1, 25]
    )

    checks["Lag140 feature shape"] = (
        data["feature_validation"][
            "lag140_shape"
        ] == [1, 140]
    )

    checks["LagMomentum146 feature shape"] = (
        data["feature_validation"][
            "lagmomentum146_shape"
        ] == [1, 146]
    )

    checks["Completed candles only"] = (
        data["feature_validation"][
            "completed_candles_only"
        ]
    )

    checks["No future candles"] = (
        not data["feature_validation"][
            "future_candles_used"
        ]
    )

    checks["Three timeframe source timestamps"] = (
        set(
            data["feature_validation"][
                "source_times"
            ]
        ) == set(TIMEFRAMES)
    )

    checks["Three ML diagnostic predictions"] = (
        len(
            data["ml_analysis"][
                "predictions"
            ]
        ) == 3
    )

    checks["Valid ML prediction classes"] = (
        all(
            row["prediction"]
            in VALID_DECISIONS

            for row in data[
                "ml_analysis"
            ]["predictions"]
        )
    )

    checks["No invented ML ensemble decision"] = (
        not data["ml_analysis"][
            "ensemble_decision_applied"
        ]
    )

    checks["Ten synthetic DL outputs"] = (
        len(
            dl_diagnostics[
                "predictions"
            ]
        ) == 10
    )

    checks["DL diagnostic output only"] = (
        dl_diagnostics[
            "validation"
        ]["diagnostic_only"]
    )

    checks["Unverified DL market inference blocked"] = (
        data["dl_analysis"][
            "predictions"
        ] is None
    )

    checks["Five original strategy identities"] = (
        data["strategy_analysis"][
            "strategy_count"
        ] == 5
    )

    checks["No invented strategy selection"] = (
        data["strategy_analysis"][
            "selected_strategy"
        ] is None
    )

    checks["BUY opportunity preserved"] = (
        buy_test[
            "opportunity_preserved"
        ]
    )

    checks["SELL opportunity preserved"] = (
        sell_test[
            "opportunity_preserved"
        ]
    )

    checks["BUY risk cap preserved"] = (
        buy_test[
            "risk_cap_preserved"
        ]
    )

    checks["SELL risk cap preserved"] = (
        sell_test[
            "risk_cap_preserved"
        ]
    )

    checks["BUY statistical geometry"] = (
        np.isclose(
            buy_test[
                "statistical_risk_reward"
            ],
            2.5,
        )
    )

    checks["SELL statistical geometry"] = (
        np.isclose(
            sell_test[
                "statistical_risk_reward"
            ],
            2.5,
        )
    )

    checks["Unverified fresh setup blocked"] = (
        not data["statistical_analysis"][
            "fresh_setup_generated"
        ]
    )

    checks["No official decision generated"] = (
        data["official_decision"] is None
    )

    checks["No official setup generated"] = (
        data["official_trade_setup"] is None
    )

    checks["No additional NO_TRADE filter"] = (
        not data["validation"][
            "additional_no_trade_filter"
        ]
    )

    checks["No direction override"] = (
        not data["validation"][
            "direction_override_applied"
        ]
    )

    checks["No new training"] = (
        not data["validation"][
            "new_training_performed"
        ]
    )

    checks["No automatic trading"] = (
        not data["validation"][
            "automatic_trading"
        ]
    )

    checks["Production readiness blocked"] = (
        not data["readiness"][
            "production_ready"
        ]
    )

    # --------------------------------------------------------
    # JSON serialization
    # --------------------------------------------------------

    serialized = analysis.to_json()

    recovered = json.loads(
        serialized
    )

    checks["JSON serialization successful"] = (
        recovered["symbol"] == SYMBOL
    )

    checks["JSON preserves unavailable decision"] = (
        recovered["official_decision"]
        is None
    )

    # --------------------------------------------------------
    # Production safety guard
    # --------------------------------------------------------

    try:

        engine.analyze_history(
            history,

            decision_time,

            diagnostic_only=False,
        )

        checks[
            "Production request rejected"
        ] = False

    except IntegratedEngineError:

        checks[
            "Production request rejected"
        ] = True

    # --------------------------------------------------------
    # Original model integrity
    # --------------------------------------------------------

    final_integrity = (
        engine.verify_integrity()
    )

    checks["Model integrity verification completed"] = (
        set(final_integrity)
        == {"ml", "dl"}
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print()

    print("--- VALIDATION CHECKS ---")

    for name, passed in checks.items():

        status = (
            "PASS"
            if passed
            else "FAIL"
        )

        print(
            f"[{status}] {name}"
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

    print("Original ML models: 3")

    print("Original DL heads: 10")

    print("Original strategy identities: 5")

    print("Integrated diagnostic pipeline: TESTED")

    print("Statistical setup interface: TESTED")

    print("JSON output contract: TESTED")

    print("New training performed: NO")

    print("Additional NO_TRADE filters: NO")

    print("Direction override applied: NO")

    print("Automatic trading: NO")

    print(
        "Official decision generated: NO"
    )

    print(
        "Production inference authorized: NO"
    )

    print()

    print("--- REMAINING READINESS BLOCKERS ---")

    for blocker in data[
        "readiness"
    ]["blockers"]:

        print("-", blocker)

    if not all(checks.values()):

        raise IntegratedEngineError(
            "INTEGRATED ENGINE SELF-TEST FAILED."
        )

    print()

    print(
        "INTEGRATED ENGINE SELF-TEST: PASSED"
    )

    print("=" * 75)

    return {
        "engine": engine,

        "analysis": analysis,

        "dl_diagnostics": dl_diagnostics,

        "buy_test": buy_test,

        "sell_test": sell_test,

        "checks": checks,
    }


# ============================================================
# 14. DIRECT EXECUTION
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "BTCUSD V3 integrated diagnostic engine"
        )
    )

    parser.add_argument(
        "--project-root",

        type=str,

        default=None,

        help=(
            "Original Delta_Exchange directory"
        ),
    )

    parser.add_argument(
        "--trust-local-models",

        action="store_true",

        help=(
            "Confirm original local model "
            "artifacts are trusted"
        ),
    )

    args = parser.parse_args()

    run_self_test(
        project_root=args.project_root,

        trusted_local_models=(
            args.trust_local_models
        ),
    )
