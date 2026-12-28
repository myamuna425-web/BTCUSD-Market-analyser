
# ============================================================
# STEP 9G.7E.3 — FROZEN STOP-LOSS GRU INFERENCE
# ============================================================

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from tensorflow import keras

from fresh_entry_gru import (
    verified_path,
    file_hash,
    require
)


ROOT = Path(__file__).resolve().parent

FOLD = 3
BATCH_SIZE = 16
PROBE_COUNT = 294

PROBE_KEYS = [
    "Direction_Sign",
    "Entry_Offset_ATR",
    "Validity_Bars",
    "Stop_Distance_ATR"
]

BINARY_HEADS = [
    "sl_touch",
    "sl_before_move",
    "recovery_entry",
    "recovery_300"
]

HEADS = [
    *BINARY_HEADS,
    "adverse",
    "sl_timing"
]

PREDICTION_COLUMNS = [
    f"GRU_{head}"
    for head in HEADS
]


# ============================================================
# 1. FROZEN STOP-LOSS GRU ENGINE
# ============================================================

class FreshStopGRU:

    def __init__(self, root):

        self.root = Path(root).resolve()

        self.model_path = verified_path(
            self.root,
            "17C2",
            "GRU_Stop_Best.keras",
            FOLD
        )

        self.scaler_path = verified_path(
            self.root,
            "17C2",
            "Fit_Only_Scalers.joblib",
            FOLD
        )

        self.ready_path = verified_path(
            self.root,
            "17B1",
            "V3_TRAIN_Entry_Learning_Inputs.joblib"
        )

        package = joblib.load(
            self.scaler_path
        )

        ready = joblib.load(
            self.ready_path
        )

        self.scaler = package[
            "Sequence_Scaler"
        ]

        self.feature_names = list(
            package["Feature_Names"]
        )

        self.registry = package[
            "Probe_Registry"
        ].reset_index(drop=True).copy()

        require(
            self.feature_names
            == list(ready["Feature_Names"]),
            "Feature order mismatch."
        )

        require(
            len(self.feature_names) == 38
            and self.scaler.n_features_in_ == 38,
            "Invalid feature width."
        )

        require(
            len(self.registry) == PROBE_COUNT,
            "Invalid probe count."
        )

        require(
            set(
                PROBE_KEYS + ["Probe_Position"]
            ).issubset(self.registry.columns),
            "Invalid probe registry schema."
        )

        require(
            np.array_equal(
                self.registry["Probe_Position"],
                np.arange(PROBE_COUNT)
            ),
            "Probe position mismatch."
        )

        expected_registry = (
            pd.MultiIndex.from_product(
                [
                    [-1, 1],
                    [
                        0, 0.25, 0.5,
                        0.75, 1, 1.5, 2
                    ],
                    [1, 2, 4],
                    [
                        0.25, 0.5, 0.75,
                        1, 1.5, 2, 3
                    ]
                ],
                names=PROBE_KEYS
            ).to_frame(index=False)
        )

        require(
            np.array_equal(
                self.registry[
                    PROBE_KEYS
                ].to_numpy(),
                expected_registry.to_numpy()
            ),
            "Original stop probe ordering mismatch."
        )

        normalization = np.asarray(
            package["Probe_Normalization"],
            dtype=np.float32
        )

        require(
            np.array_equal(
                normalization,
                [1.0, 2.0, 4.0, 3.0]
            ),
            "Probe normalization mismatch."
        )

        self.probe_matrix = (
            self.registry[PROBE_KEYS]
            .to_numpy(dtype=np.float32)
            .copy()
        )

        # Original Cell 17C.2 normalization.
        self.probe_matrix[:, 1] /= 2.0
        self.probe_matrix[:, 2] /= 4.0
        self.probe_matrix[:, 3] /= 3.0

        # ====================================================
        # 2. CHRONOLOGICAL CONTRACT
        # ====================================================

        fold = next(
            item for item in ready["Folds"]
            if int(item["Fold"]) == FOLD
        )

        self.fit_rows = np.asarray(
            fold["Fit_Indices"],
            dtype=np.int64
        )

        self.early_rows = np.asarray(
            fold["Early_Stop_Indices"],
            dtype=np.int64
        )

        self.eval_rows = np.asarray(
            fold["Evaluation_Indices"],
            dtype=np.int64
        )

        require(
            np.array_equal(
                self.fit_rows,
                package["Fit_Indices"]
            ),
            "Original scaler fit population mismatch."
        )

        require(
            len(self.fit_rows) == 3493
            and len(self.early_rows) == 626
            and len(self.eval_rows) == 1054,
            "Fold population mismatch."
        )

        require(
            not (
                set(self.fit_rows)
                & set(self.early_rows)
                or set(self.fit_rows)
                & set(self.eval_rows)
                or set(self.early_rows)
                & set(self.eval_rows)
            ),
            "Chronological populations overlap."
        )

        situations = (
            ready["Situation_Index"]
            .sort_values("Situation_Row")
            .reset_index(drop=True)
        )

        require(
            situations["Partition"]
            .eq("TRAIN").all(),
            "Protected partition detected."
        )

        require(
            np.array_equal(
                situations["Situation_Row"],
                np.arange(len(situations))
            ),
            "Situation row alignment mismatch."
        )

        maturity = pd.to_datetime(
            situations["Label_Maturity_Time"],
            utc=True
        )

        decisions = pd.to_datetime(
            situations["Decision_Time"],
            utc=True
        )

        require(
            maturity.iloc[self.fit_rows].max()
            < decisions.iloc[self.early_rows].min(),
            "Fit embargo violated."
        )

        require(
            maturity.iloc[self.early_rows].max()
            < decisions.iloc[self.eval_rows].min(),
            "Early-stop embargo violated."
        )

        self.latest_learning_maturity = (
            maturity.iloc[self.early_rows].max()
        )

        # ====================================================
        # 3. LOAD FROZEN MODEL
        # ====================================================

        self.model = keras.models.load_model(
            self.model_path,
            compile=False
        )

        self.model.trainable = False

        print("Frozen Stop GRU: LOADED")
        print("Original scaler: VERIFIED")
        print("Feature order: VERIFIED")
        print("294-probe registry: VERIFIED")
        print("Chronological embargo: VERIFIED")

    # ========================================================
    # 4. FRESH INFERENCE
    # ========================================================

    def predict(
        self,
        sequences,
        decision_times,
        feature_names
    ):

        require(
            list(feature_names)
            == self.feature_names,
            "Incoming feature order mismatch."
        )

        X = np.asarray(
            sequences,
            dtype=np.float32
        )

        if X.ndim == 2:
            X = X[None, ...]

        require(
            X.ndim == 3
            and X.shape[1:] == (64, 38)
            and len(X) > 0,
            "Invalid sequence dimensions."
        )

        require(
            np.isfinite(X).all(),
            "Non-finite market inputs."
        )

        n = len(X)

        times = pd.DatetimeIndex(
            pd.to_datetime(
                np.atleast_1d(decision_times),
                utc=True
            )
        )

        require(
            len(times) == n
            and not times.isna().any()
            and (
                times > self.latest_learning_maturity
            ).all(),
            "Invalid decision time or embargo."
        )

        scaled = self.scaler.transform(
            X.reshape(-1, 38)
        ).reshape(
            X.shape
        ).astype(np.float32)

        require(
            np.isfinite(scaled).all(),
            "Non-finite scaled inputs."
        )

        probes = np.broadcast_to(
            self.probe_matrix,
            (n, PROBE_COUNT, 4)
        ).copy()

        predictions = self.model.predict(
            {
                "market_sequence": scaled,
                "stop_probe": probes
            },
            batch_size=BATCH_SIZE,
            verbose=0
        )

        require(
            isinstance(predictions, dict)
            and set(predictions) == set(HEADS),
            "Original prediction heads mismatch."
        )

        for name, value in predictions.items():

            require(
                value.shape
                == (n, PROBE_COUNT, 1)
                and np.isfinite(value).all(),
                f"Invalid prediction tensor: {name}"
            )

        # ====================================================
        # 5. ORIGINAL PREDICTION DECODING
        # ====================================================

        decoded = {
            name: values[..., 0]
            for name, values in predictions.items()
        }

        decoded["adverse"] = np.expm1(
            decoded["adverse"]
        )

        decoded["sl_timing"] = np.clip(
            np.expm1(decoded["sl_timing"]),
            1.0,
            47.0
        )

        require(
            all(
                np.isfinite(value).all()
                for value in decoded.values()
            ),
            "Non-finite decoded predictions."
        )

        result = pd.concat(
            [self.registry] * n,
            ignore_index=True
        )

        result.insert(
            0,
            "Input_Row",
            np.repeat(
                np.arange(n),
                PROBE_COUNT
            )
        )

        result["Decision_Time"] = (
            times.repeat(PROBE_COUNT)
        )

        for head in HEADS:

            result[f"GRU_{head}"] = (
                decoded[head].ravel()
            )

        for head in BINARY_HEADS:

            require(
                result[f"GRU_{head}"]
                .between(0, 1).all(),
                f"Invalid probability: {head}"
            )

        require(
            result["GRU_adverse"].ge(0).all(),
            "Invalid adverse excursion."
        )

        require(
            result["GRU_sl_timing"]
            .between(1, 47).all(),
            "Invalid SL timing."
        )

        result["Fold"] = FOLD

        result["Prediction_Is_Conditional"] = True
        result["Evaluation_Outcome_Used_As_Input"] = False
        result["Trade_Authorized"] = False
        result["Additional_NO_TRADE_Gate"] = False
        result["DL_Direction_Override"] = False

        return result


# ============================================================
# 6. HISTORICAL PREDICTION PARITY TEST
# ============================================================

def historical_test(root):

    root = Path(root).resolve()

    print("=" * 70)
    print("STEP 9G.7E.3 - FROZEN STOP GRU INFERENCE")
    print("=" * 70)

    engine = FreshStopGRU(root)

    reference_path = verified_path(
        root,
        "17C2",
        "GRU_Stop_Chronological_Predictions.joblib"
    )

    protected_paths = [
        engine.model_path,
        engine.scaler_path,
        engine.ready_path,
        reference_path
    ]

    hashes_before = {
        path: file_hash(path)
        for path in protected_paths
    }

    ready = joblib.load(
        engine.ready_path
    )

    situations = (
        ready["Situation_Index"]
        .sort_values("Situation_Row")
        .reset_index(drop=True)
    )

    ids = engine.eval_rows

    X = np.asarray(
        ready["X_Sequences"],
        dtype=np.float32
    )[ids]

    selected = situations.iloc[ids]

    reference = joblib.load(
        reference_path
    )

    reference = reference.loc[
        reference["Fold"].eq(FOLD)
    ].copy()

    keys = [
        "Situation_Row",
        "Probe_Position"
    ]

    reference = reference.sort_values(
        keys
    ).reset_index(drop=True)

    expected_count = (
        len(ids) * PROBE_COUNT
    )

    require(
        expected_count == 309876
        and len(reference) == expected_count,
        "Historical population mismatch."
    )

    require(
        not reference.duplicated(keys).any(),
        "Duplicate historical probe identities."
    )

    require(
        reference["Partition"]
        .eq("TRAIN").all(),
        "Protected reference partition detected."
    )

    require(
        not reference[
            "Evaluation_Outcome_Used_As_Input"
        ].any(),
        "Invalid historical provenance."
    )

    require(
        reference[
            "Prediction_Is_Conditional"
        ].all(),
        "Conditional prediction contract mismatch."
    )

    print()
    print("Evaluation situations:", len(ids))
    print("Market sequences:", X.shape)
    print("Expected probes:", expected_count)

    result = engine.predict(
        sequences=X,
        decision_times=selected[
            "Decision_Time"
        ].to_numpy(),
        feature_names=ready["Feature_Names"]
    )

    result["Situation_Row"] = np.repeat(
        ids,
        PROBE_COUNT
    )

    result = result.sort_values(
        keys
    ).reset_index(drop=True)

    identity_columns = keys + PROBE_KEYS

    require(
        np.array_equal(
            result[identity_columns].to_numpy(),
            reference[identity_columns].to_numpy()
        ),
        "Historical probe identity mismatch."
    )

    require(
        np.array_equal(
            pd.to_datetime(
                result["Decision_Time"],
                utc=True
            ).to_numpy(),
            pd.to_datetime(
                reference["Decision_Time"],
                utc=True
            ).to_numpy()
        ),
        "Historical decision time mismatch."
    )

    # ========================================================
    # 7. NUMERICAL VALIDATION
    # ========================================================

    print()
    print("--- PREDICTION PARITY ---")

    checks = []
    max_errors = []

    for column in PREDICTION_COLUMNS:

        actual = result[column].to_numpy(
            dtype=np.float64
        )

        expected = reference[column].to_numpy(
            dtype=np.float64
        )

        require(
            np.isfinite(actual).all()
            and np.isfinite(expected).all(),
            f"Non-finite comparison: {column}"
        )

        matched = np.isclose(
            actual,
            expected,
            rtol=1e-5,
            atol=1e-5
        )

        count = int(matched.sum())

        max_error = float(
            np.max(
                np.abs(actual - expected)
            )
        )

        passed = bool(matched.all())

        checks.append(passed)
        max_errors.append(max_error)

        print(
            f"{column:25s} "
            f"{count}/{expected_count} "
            f"| Max error: {max_error:.10g} "
            f"| {'PASS' if passed else 'FAIL'}"
        )

    unchanged = all(
        file_hash(path) == digest
        for path, digest in hashes_before.items()
    )

    require(
        unchanged,
        "Protected artifact changed."
    )

    passed = all(checks)

    # ========================================================
    # 8. COMPACT FINAL SUMMARY
    # ========================================================

    print()
    print("=" * 70)

    print(
        "FROZEN STOP GRU INFERENCE:",
        "PASSED" if passed else "FAILED"
    )

    print("=" * 70)

    print("Fold:", FOLD)
    print("Evaluation situations: 1054/1054")
    print("Probe identity parity: 309876/309876")

    print(
        "Prediction columns:",
        f"{sum(checks)}/{len(checks)}"
    )

    print(
        "Maximum numerical error:",
        max(max_errors)
    )

    print("Original prediction heads: 6/6")
    print("Original scaler preserved: YES")
    print("Original probe normalization: YES")
    print("Conditional prediction contract: YES")
    print("New training: NO")
    print("Protected artifacts modified: NO")
    print("Additional NO_TRADE filters: NO")
    print("Direction override: NO")
    print("Fresh candle GRU parity: NOT TESTED")
    print("GRU-assisted ranking: NOT TESTED")
    print("Profitability verified: NO")
    print("Production ready: NO")
    print("=" * 70)

    require(
        passed,
        "Historical Stop GRU parity failed."
    )


if __name__ == "__main__":

    historical_test(ROOT)
