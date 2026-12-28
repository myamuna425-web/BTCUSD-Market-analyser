
# ============================================================
# STEP 9G.7E.4 — FROZEN COVER GRU INFERENCE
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

GROUP_COUNT = 42
ACTION_COUNT = 18
PROBE_COUNT = 756

BINARY_HEADS = [
    "Cover_Activated",
    "Protected_Exit",
    "Cover_Improved",
    "Cover_Worsened",
    "Loss_Reduced",
    "Premature_Cover",
    "Winner_Lost"
]

REGRESSION_HEAD = "Net_Improvement_ATR"

HEADS = [
    *BINARY_HEADS,
    REGRESSION_HEAD
]

PREDICTION_COLUMNS = [
    f"GRU_{head}" for head in HEADS
]

IDENTITY_COLUMNS = [
    "Situation_Row",
    "Group_ID",
    "Action_ID"
]


# ============================================================
# 1. FROZEN COVER GRU ENGINE
# ============================================================

class FreshCoverGRU:

    def __init__(self, root):

        self.root = Path(root).resolve()

        self.model_path = verified_path(
            self.root,
            "17E2",
            "GRU_Cover_Best.keras",
            FOLD
        )

        self.scaler_path = verified_path(
            self.root,
            "17E2",
            "Fit_Only_Scalers.joblib",
            FOLD
        )

        self.ready_path = verified_path(
            self.root,
            "17E1",
            "V3_TRAIN_Cover_Learning_Inputs.joblib"
        )

        package = joblib.load(
            self.scaler_path
        )

        ready = joblib.load(
            self.ready_path
        )

        self.sequence_scaler = package[
            "Sequence_Scaler"
        ]

        self.atr_scaler = package[
            "ATR_Log_Scaler"
        ]

        self.feature_names = list(
            package["Feature_Names"]
        )

        require(
            self.feature_names
            == list(ready["Feature_Names"]),
            "Original feature order mismatch."
        )

        require(
            len(self.feature_names) == 38
            and self.sequence_scaler.n_features_in_ == 38
            and self.atr_scaler.n_features_in_ == 1,
            "Invalid scaler dimensions."
        )

        # ====================================================
        # 2. ORIGINAL GROUP AND ACTION REGISTRY
        # ====================================================

        self.groups = ready[
            "Entry_Group_Registry"
        ].reset_index(drop=True).copy()

        self.actions = ready[
            "Action_Registry"
        ].reset_index(drop=True).copy()

        self.action_positions = np.asarray(
            ready["Learning_Action_Positions"],
            dtype=np.int64
        )

        require(
            len(self.groups) == GROUP_COUNT
            and len(self.actions) == 21
            and len(self.action_positions) == ACTION_COUNT,
            "Original registry dimensions mismatch."
        )

        require(
            np.array_equal(
                self.groups["Group_ID"],
                np.arange(GROUP_COUNT)
            ),
            "Group registry order mismatch."
        )

        require(
            np.array_equal(
                self.actions["Action_ID"],
                np.arange(21)
            ),
            "Action registry order mismatch."
        )

        require(
            len(np.unique(self.action_positions))
            == ACTION_COUNT
            and self.action_positions.min() >= 0
            and self.action_positions.max() < 21,
            "Invalid learning action positions."
        )

        self.action_ids = (
            self.actions.iloc[self.action_positions]
            ["Action_ID"]
            .to_numpy(dtype=np.int64)
        )

        require(
            len(np.unique(self.action_ids))
            == ACTION_COUNT,
            "Duplicate cover actions."
        )

        # ====================================================
        # 3. RECONSTRUCT ORIGINAL PROBE FEATURES
        # ====================================================

        group_features = np.asarray(
            ready["Group_Features"],
            dtype=np.float32
        )

        action_features = np.asarray(
            ready["Action_Features"],
            dtype=np.float32
        )[self.action_positions]

        require(
            group_features.shape == (42, 3)
            and action_features.shape == (18, 8),
            "Probe feature dimensions mismatch."
        )

        self.probe_matrix = np.concatenate(
            [
                np.broadcast_to(
                    group_features[:, None, :],
                    (42, 18, 3)
                ),

                np.broadcast_to(
                    action_features[None, :, :],
                    (42, 18, 8)
                )
            ],
            axis=-1
        ).reshape(756, 11)

        saved_probe_matrix = np.asarray(
            package["Probe_Features"],
            dtype=np.float32
        )

        require(
            self.probe_matrix.shape == (756, 11)
            and np.isfinite(self.probe_matrix).all(),
            "Invalid reconstructed probe matrix."
        )

        require(
            np.array_equal(
                self.probe_matrix,
                saved_probe_matrix
            ),
            "Original probe feature parity failed."
        )

        self.registry = pd.DataFrame({
            "Group_ID": np.repeat(
                self.groups["Group_ID"].to_numpy(),
                ACTION_COUNT
            ),

            "Action_ID": np.tile(
                self.action_ids,
                GROUP_COUNT
            )
        })

        require(
            len(self.registry) == PROBE_COUNT
            and not self.registry.duplicated().any(),
            "Invalid cover probe identities."
        )

        # ====================================================
        # 4. CHRONOLOGICAL CONTRACT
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
            len(self.fit_rows) == 3493
            and len(self.early_rows) == 626
            and len(self.eval_rows) == 1054,
            "Original fold population mismatch."
        )

        require(
            np.array_equal(
                self.fit_rows,
                package["Fit_Indices"]
            ),
            "Original scaler fit population mismatch."
        )

        combined = np.concatenate([
            self.fit_rows,
            self.early_rows,
            self.eval_rows
        ])

        require(
            len(np.unique(combined))
            == len(combined),
            "Chronological populations overlap."
        )

        situations = (
            ready["Situation_Index"]
            .reset_index(drop=True)
        )

        require(
            situations["Partition"].eq("TRAIN").all(),
            "Unexpected protected partition."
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
        # 5. LOAD FROZEN MODEL
        # ====================================================

        self.model = keras.models.load_model(
            self.model_path,
            compile=False
        )

        self.model.trainable = False

        print("Frozen Cover GRU: LOADED")
        print("Sequence scaler: VERIFIED")
        print("Log-ATR scaler: VERIFIED")
        print("756-probe registry: VERIFIED")
        print("Probe feature parity: VERIFIED")
        print("Chronological embargo: VERIFIED")

    # ========================================================
    # 6. FRESH INFERENCE
    # ========================================================

    def predict(
        self,
        sequences,
        reference_atr,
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
            "Non-finite market features."
        )

        n = len(X)

        # Preserve original float32 ATR input.
        atr = np.asarray(
            reference_atr,
            dtype=np.float32
        ).reshape(-1)

        require(
            len(atr) == n
            and np.isfinite(atr).all()
            and (atr > 0).all(),
            "Invalid reference ATR."
        )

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

        # Original Cell 17E.2 preprocessing.
        scaled_sequence = (
            self.sequence_scaler.transform(
                X.reshape(-1, 38)
            )
            .reshape(-1, 64, 38)
            .astype(np.float32)
        )

        scaled_atr = (
            self.atr_scaler.transform(
                np.log(atr[:, None])
            )
            .astype(np.float32)
        )

        probes = np.broadcast_to(
            self.probe_matrix,
            (n, PROBE_COUNT, 11)
        ).copy()

        require(
            np.isfinite(scaled_sequence).all()
            and np.isfinite(scaled_atr).all(),
            "Non-finite scaled inputs."
        )

        # Original model input order:
        # sequence, log-ATR, cover probes.
        predictions = self.model.predict(
            [
                scaled_sequence,
                scaled_atr,
                probes
            ],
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
                value.shape == (
                    n, PROBE_COUNT, 1
                )
                and np.isfinite(value).all(),
                f"Invalid prediction tensor: {name}"
            )

        # ====================================================
        # 7. ORIGINAL RAW PREDICTIONS
        # ====================================================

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

        result["Reference_ATR15"] = (
            np.repeat(atr, PROBE_COUNT)
        )

        # Original outputs require no inverse
        # log transformation or probability correction.

        for head in HEADS:

            result[f"GRU_{head}"] = (
                predictions[head].reshape(-1)
            )

        for head in BINARY_HEADS:

            require(
                result[f"GRU_{head}"]
                .between(0, 1).all(),
                f"Invalid probability: {head}"
            )

        result["Fold"] = FOLD
        result["Prediction_Is_Conditional"] = True
        result["Evaluation_Outcome_Used_As_Input"] = False
        result["Trade_Authorized"] = False
        result["Additional_NO_TRADE_Gate"] = False
        result["DL_Direction_Override"] = False

        return result


# ============================================================
# 8. ORIGINAL PROBABILITY CONSISTENCY AUDIT
# ============================================================

def consistency_audit(frame):

    pairs = [
        ("Protected_Exit", "Cover_Activated"),
        ("Cover_Improved", "Cover_Activated"),
        ("Cover_Worsened", "Cover_Activated"),
        ("Loss_Reduced", "Cover_Improved"),
        ("Premature_Cover", "Protected_Exit"),
        ("Winner_Lost", "Cover_Worsened")
    ]

    violations = {}

    for child, parent in pairs:

        violations[f"{child} > {parent}"] = int(
            (
                frame[f"GRU_{child}"]
                > frame[f"GRU_{parent}"] + 1e-6
            ).sum()
        )

    violations["Improved + Worsened > 1"] = int(
        (
            frame["GRU_Cover_Improved"]
            + frame["GRU_Cover_Worsened"]
            > 1 + 1e-6
        ).sum()
    )

    return violations


# ============================================================
# 9. HISTORICAL PREDICTION PARITY
# ============================================================

def historical_test(root):

    root = Path(root).resolve()

    print("=" * 70)
    print("STEP 9G.7E.4 - FROZEN COVER GRU INFERENCE")
    print("=" * 70)

    engine = FreshCoverGRU(root)

    reference_path = verified_path(
        root,
        "17E2",
        "GRU_Cover_All_Probe_Predictions.joblib",
        FOLD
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

    situations = ready[
        "Situation_Index"
    ].reset_index(drop=True)

    ids = engine.eval_rows

    X = np.asarray(
        ready["X_Sequences"],
        dtype=np.float32
    )[ids]

    atr = np.asarray(
        ready["Reference_ATR15"],
        dtype=np.float32
    )[ids]

    selected = situations.iloc[ids]

    reference = joblib.load(
        reference_path
    )

    reference = reference.sort_values(
        IDENTITY_COLUMNS
    ).reset_index(drop=True)

    expected_count = len(ids) * PROBE_COUNT

    require(
        expected_count == 796824
        and len(reference) == expected_count,
        "Historical population mismatch."
    )

    require(
        reference["Fold"].eq(FOLD).all(),
        "Original reference fold mismatch."
    )

    require(
        not reference.duplicated(
            IDENTITY_COLUMNS
        ).any(),
        "Duplicate historical cover probes."
    )

    require(
        reference["Prediction_Is_Conditional"].all(),
        "Conditional prediction contract mismatch."
    )

    require(
        not reference[
            "Evaluation_Outcome_Used_As_Input"
        ].any(),
        "Invalid historical provenance."
    )

    require(
        not reference["Trade_Authorized"].any(),
        "Unexpected trade authorization."
    )

    print()
    print("Evaluation situations:", len(ids))
    print("Market sequences:", X.shape)
    print("Expected probes:", expected_count)

    result = engine.predict(
        sequences=X,
        reference_atr=atr,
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
        IDENTITY_COLUMNS
    ).reset_index(drop=True)

    require(
        np.array_equal(
            result[IDENTITY_COLUMNS].to_numpy(),
            reference[IDENTITY_COLUMNS].to_numpy()
        ),
        "Historical cover probe identity mismatch."
    )

    # ========================================================
    # 10. NUMERICAL VALIDATION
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
            f"{column:27s} "
            f"{count}/{expected_count} "
            f"| Max error: {max_error:.10g} "
            f"| {'PASS' if passed else 'FAIL'}"
        )

    # ========================================================
    # 11. RAW PROBABILITY CONSISTENCY
    # ========================================================

    actual_violations = consistency_audit(
        result
    )

    original_violations = consistency_audit(
        reference
    )

    print()
    print("--- PROBABILITY CONSISTENCY AUDIT ---")

    for name in original_violations:

        original = original_violations[name]
        reconstructed = actual_violations[name]

        print(
            f"{name}: "
            f"Original={original} "
            f"| Reconstructed={reconstructed}"
        )

    consistency_matches = (
        actual_violations == original_violations
    )

    total_violations = sum(
        actual_violations.values()
    )

    print(
        "Consistency count parity:",
        "PASS" if consistency_matches else "DIFFERENCE"
    )

    print(
        "Total raw violations:",
        total_violations
    )

    # No probability corrections are applied.
    # Existing violations are disclosed separately
    # from numerical inference parity.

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
    # 12. COMPACT FINAL SUMMARY
    # ========================================================

    print()
    print("=" * 70)

    print(
        "FROZEN COVER GRU INFERENCE:",
        "PASSED" if passed else "FAILED"
    )

    print("=" * 70)

    print("Fold:", FOLD)
    print("Evaluation situations: 1054/1054")
    print("Probe identity parity: 796824/796824")

    print(
        "Prediction columns:",
        f"{sum(checks)}/{len(checks)}"
    )

    print(
        "Maximum numerical error:",
        max(max_errors)
    )

    print("Original prediction heads: 8/8")
    print("Original sequence scaler preserved: YES")
    print("Original log-ATR scaler preserved: YES")
    print("Original probe feature parity: YES")

    print(
        "Probability consistency count parity:",
        "YES" if consistency_matches else "NO"
    )

    print(
        "Raw probability violations:",
        total_violations
    )

    print(
        "Probability consistency resolved:",
        "YES" if total_violations == 0 else "NO"
    )

    print("Probability corrections applied: NO")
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
        "Historical Cover GRU parity failed."
    )


if __name__ == "__main__":

    historical_test(ROOT)
