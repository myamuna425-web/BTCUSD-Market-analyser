# ============================================================
# STEP 9H.3 — ORIGINAL GRU AND LSTM INTEGRATION
# ============================================================

from pathlib import Path
from contextlib import redirect_stdout
import io

import numpy as np
import pandas as pd

from combined_ml_strategy import (
    CombinedMLStrategy,
    directional_history,
)

from original_dl_features import OriginalDLFeatureEngine

from original_dl_inference import (
    predict_target,
    TARGET_INDICES,
)

from dl_engine import DLEngine


ROOT = Path(__file__).resolve().parent

ARCHITECTURES = ("GRU", "LSTM")

TARGETS = tuple(TARGET_INDICES)

EXPECTED_MODELS = {
    f"{architecture}_{target}"
    for architecture in ARCHITECTURES
    for target in TARGETS
}


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


# ============================================================
# 01. COMBINED ORIGINAL DL ENGINE
# ============================================================

class CombinedOriginalDL:

    def __init__(self, root, trusted_local_models=False):

        self.root = Path(root).resolve()

        self.combined = CombinedMLStrategy(
            self.root,
            trusted_local_models=trusted_local_models
        )

        self.features = OriginalDLFeatureEngine()

        self.dl = DLEngine(
            project_root=self.root,
            trusted_local_models=trusted_local_models
        )

        self.dl.load_models()

        require(
            set(self.dl.models) == EXPECTED_MODELS,
            "Original DL model registry mismatch."
        )

    # --------------------------------------------------------
    # Combined inference
    # --------------------------------------------------------

    def analyze(self, history, decision_time):

        decision = pd.Timestamp(decision_time)

        require(
            decision.tzinfo is not None,
            "Timezone-aware decision required."
        )

        decision = decision.tz_convert("UTC")

        # A. Completed candles only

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

        frame = frame.loc[
            frame["time"] + pd.Timedelta(minutes=15)
            <= decision
        ].sort_values("time").reset_index(drop=True)

        require(
            len(frame) >= 64,
            "Insufficient completed history."
        )

        # B. Preserve original ML and strategy analysis

        combined = self.combined.analyze(
            frame,
            decision
        )

        # C. Reconstruct original 62-feature DL sequence

        features = self.features.build_sequence(
            frame,
            decision
        )

        sequence = features["sequence"]

        require(
            sequence.shape == (1, 64, 62),
            "Original DL sequence shape mismatch."
        )

        require(
            sequence.dtype == np.float32,
            "Original DL sequence dtype mismatch."
        )

        require(
            np.isfinite(sequence).all(),
            "Invalid original DL sequence."
        )

        require(
            features["sequence_times"][-1] == decision,
            "DL decision timestamp mismatch."
        )

        # D. Original model integrity before inference

        integrity_before = self.dl.verify_integrity()

        # E. Original GRU and LSTM predictions

        predictions = {}

        for architecture in ARCHITECTURES:

            for target in TARGETS:

                name = f"{architecture}_{target}"

                model = self.dl.models[name]

                result = predict_target(
                    model,
                    sequence,
                    target
                )

                require(
                    len(result) == 210,
                    f"{name}: configuration count mismatch."
                )

                require(
                    result["Configuration_ID"].is_unique,
                    f"{name}: duplicate configuration."
                )

                predictions[name] = result

        # F. Integrity after inference

        integrity_after = self.dl.verify_integrity()

        require(
            integrity_before == integrity_after,
            "Original DL integrity changed."
        )

        require(
            len(predictions) == 10,
            "Incomplete original DL predictions."
        )

        # G. Preserve original direction and opportunity

        combined["original_dl_analysis"] = {

            "status": "DIAGNOSTIC_COMPLETE",

            "model_count": len(predictions),

            "gru_count": 5,

            "lstm_count": 5,

            "sequence_shape": sequence.shape,

            "decision_time": decision,

            "sequence_times": features["sequence_times"],

            "source_times": features["source_times"],

            "unknown_categories": features[
                "unknown_categories"
            ],

            "predictions": predictions,

            "configuration_rows": sum(
                len(result)
                for result in predictions.values()
            ),

            "integrity_before": integrity_before,

            "integrity_after": integrity_after,

            "exact_preprocessing_parity": False,

            "execution_class_decoding_verified": False,

            "diagnostic_only": True,

            "direction_override": False,

            "additional_no_trade_filter": False,

            "entry_optimization_applied": False,

            "production_ready": False
        }

        return combined


# ============================================================
# 02. CORRECTED SYNTHETIC TEST DATA
# ============================================================

def corrected_history(direction):

    history, decision = directional_history(
        direction
    )

    # Preserve directional trend while allowing
    # positive and negative candle-to-candle returns.

    fluctuation = 12 * np.sin(
        np.arange(len(history)) * np.pi / 2
    )

    for column in ("open", "high", "low", "close"):

        history[column] = (
            history[column] + fluctuation
        )

    return history, decision


# ============================================================
# 03. VALIDATION
# ============================================================

def self_test():

    print("=" * 65)
    print("STEP 9H.3 - ORIGINAL GRU AND LSTM INTEGRATION")
    print("=" * 65)

    checks = {}
    total_rows = 0

    # Load existing trusted local models once.

    with redirect_stdout(io.StringIO()):

        engine = CombinedOriginalDL(
            ROOT,
            trusted_local_models=True
        )

    checks["Original model registry"] = (
        set(engine.dl.models) == EXPECTED_MODELS
    )

    for direction in ("BUY", "SELL"):

        history, decision = corrected_history(
            direction
        )

        baseline = engine.combined.analyze(
            history,
            decision
        )

        result = engine.analyze(
            history,
            decision
        )

        dl = result["original_dl_analysis"]

        predictions = dl["predictions"]

        total_rows += dl["configuration_rows"]

        prefix = direction + " | "

        # Original ML and strategy preservation

        checks[prefix + "ML preserved"] = (
            result["ml_analysis"]["predictions"]
            == baseline["ml_analysis"]["predictions"]
        )

        checks[prefix + "Strategy preserved"] = (
            result["original_setup"]
            == baseline["original_setup"]
            and result["original_setup"] is not None
            and result["original_setup"]["direction"]
            == direction
        )

        checks[prefix + "Opportunity preserved"] = (
            result["original_opportunity"]
            and result["optimization_eligible"]
        )

        checks[prefix + "Relationship preserved"] = (
            result["relationship"]
            == baseline["relationship"]
        )

        # Original DL sequence contract

        checks[prefix + "Sequence shape"] = (
            dl["sequence_shape"] == (1, 64, 62)
        )

        checks[prefix + "Sequence endpoint"] = (
            dl["sequence_times"][-1] == decision
        )

        source = dl["source_times"]

        checks[prefix + "Completed 1H alignment"] = (
            source["1H_Source_Close"]
            <= source["Decision_Time"]
        ).all()

        checks[prefix + "Completed 4H alignment"] = (
            source["4H_Source_Close"]
            <= source["Decision_Time"]
        ).all()

        checks[prefix + "Ten original DL models"] = (
            len(predictions) == 10
        )

        # Check every model's configuration registry.

        for name, table in predictions.items():

            checks[prefix + name] = (

                len(table) == 210

                and table["Configuration_ID"].is_unique

                and table["Diagnostic_Only"].all()

                and not table["Production_Ready"].any()

                and np.isfinite(
                    table.select_dtypes(
                        include=[np.number]
                    ).to_numpy()
                ).all()
            )

        # Protected output

        checks[prefix + "Official decision protected"] = (
            result["official_decision"] is None
            and result["official_trade_setup"] is None
        )

        checks[prefix + "No new filters"] = (
            not result["additional_no_trade_filter"]
            and not dl["additional_no_trade_filter"]
        )

        checks[prefix + "No direction override"] = (
            not result["direction_override"]
            and not dl["direction_override"]
        )

        checks[prefix + "DL integrity preserved"] = (
            dl["integrity_before"]
            == dl["integrity_after"]
        )

        checks[prefix + "Production protected"] = (
            not result["production_ready"]
            and not dl["production_ready"]
        )

        print(
            f"{direction} | "
            f"ML: {result['ml_analysis']['primary_direction']} | "
            f"Strategy: {result['original_setup']['direction']} | "
            f"DL models: {len(predictions)} | "
            f"Rows: {dl['configuration_rows']}"
        )

    # ========================================================
    # 04. FINAL SUMMARY
    # ========================================================

    checks["Total configuration rows"] = (
        total_rows == 4200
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

    print(f"Validation checks: {passed}/{len(checks)}")

    print("Original ML models: 3")
    print("Original strategies: 5")
    print("Original GRU models: 5")
    print("Original LSTM models: 5")
    print("Original DL sequence: 64 x 62")
    print("Configurations per model: 210")
    print("Total configuration rows:", total_rows)
    print("New training: NO")
    print("Additional NO_TRADE filters: NO")
    print("Direction override: NO")
    print("Official decision generated: NO")
    print("Exact DL numerical parity: PENDING")
    print("Profitability verified: NO")
    print("Production ready: NO")

    require(
        all(checks.values()),
        "ORIGINAL DL INTEGRATION: FAILED"
    )

    print("ORIGINAL DL INTEGRATION: PASSED")
    print("=" * 65)


if __name__ == "__main__":
    self_test()