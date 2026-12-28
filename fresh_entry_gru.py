from cloud_registration import manifest_relative

# ============================================================
# STEP 9G.7E.2 — FROZEN ENTRY GRU INFERENCE
# ============================================================

from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from tensorflow import keras


FOLD = 3
BATCH_SIZE = 32

PROBE_KEYS = [
    "Direction_Sign",
    "Entry_Offset_ATR",
    "Validity_Bars"
]

HEADS = {
    "touch",
    "timing",
    "missed_move",
    "mfe",
    "mae"
}

PREDICTION_COLUMNS = [
    "GRU_Touch",
    "GRU_Missed",
    "GRU_Timing_Bars",
    "GRU_MFE_ATR",
    "GRU_MAE_ATR",
    "GRU_MFE_Points",
    "GRU_MAE_Points"
]


def require(condition, message):

    if not bool(condition):
        raise RuntimeError(message)


def file_hash(path):

    with Path(path).open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def verified_path(root, cell, filename, fold=None):

    manifest_path = (
        root
        / "BTCUSD_V3_Integration"
        / "06_Configuration"
        / f"Cell{cell}_Checkpoint_Manifest.json"
    )

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    require(
        manifest.get(f"Cell{cell}_Passed", False),
        f"Checkpoint {cell} not passed."
    )

    matches = []

    for item in manifest["Artifacts"]:

        path = manifest_relative(item["Path"])

        if path.name != filename:
            continue

        if fold is not None:
            if f"Fold_{fold}" not in path.parts:
                continue

        matches.append(item)

    require(
        len(matches) == 1,
        f"Artifact resolution failed: {filename}"
    )

    item = matches[0]

    path = (root / manifest_relative(item["Path"])).resolve()

    require(
        path.is_relative_to(root),
        "Artifact outside project root."
    )

    require(
        path.is_file(),
        f"Missing artifact: {path}"
    )

    require(
        file_hash(path) == item["SHA256"],
        f"Hash mismatch: {filename}"
    )

    return path


class FreshEntryGRU:

    def __init__(self, root):

        self.root = Path(root).resolve()

        self.scaler_path = verified_path(
            self.root,
            "17B2",
            "Fit_Only_Scalers.joblib",
            FOLD
        )

        self.model_path = verified_path(
            self.root,
            "17B2",
            "GRU_Entry_Best.keras",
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
            len(self.feature_names) == 38,
            "Expected 38 market features."
        )

        require(
            self.scaler.n_features_in_ == 38,
            "Scaler width mismatch."
        )

        require(
            self.registry.shape == (42, 3),
            "Probe registry shape mismatch."
        )

        expected_registry = pd.MultiIndex.from_product(
            [
                [-1, 1],
                [0, 0.25, 0.5, 0.75, 1, 1.5, 2],
                [1, 2, 4]
            ],
            names=PROBE_KEYS
        ).to_frame(index=False)

        require(
            np.array_equal(
                self.registry[PROBE_KEYS].to_numpy(),
                expected_registry.to_numpy()
            ),
            "Original probe ordering mismatch."
        )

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
            "Scaler fitting population mismatch."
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
            "Fold populations overlap."
        )

        situations = (
            ready["Situation_Index"]
            .sort_values("Situation_Row")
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

        self.probe_matrix = (
            self.registry[PROBE_KEYS]
            .to_numpy(dtype=np.float32)
            .copy()
        )

        # Original deterministic normalization.
        self.probe_matrix[:, 1] /= 2.0
        self.probe_matrix[:, 2] /= 4.0

        self.model = keras.models.load_model(
            self.model_path,
            compile=False
        )

        self.model.trainable = False

        print("Frozen Entry GRU: LOADED")
        print("Original scaler: VERIFIED")
        print("Feature order: VERIFIED")
        print("Probe registry: VERIFIED")
        print("Chronological embargo: VERIFIED")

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
            "Invalid market sequence shape."
        )

        require(
            np.isfinite(X).all(),
            "Non-finite market features."
        )

        n = len(X)

        atr = np.asarray(
            reference_atr,
            dtype=np.float64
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
            "Decision precedes learning maturity."
        )

        # Original saved scaler.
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
            (n, 42, 3)
        ).copy()

        # Inference only.
        predictions = self.model.predict(
            {
                "market_sequence": scaled,
                "entry_probe": probes
            },
            batch_size=BATCH_SIZE,
            verbose=0
        )

        require(
            isinstance(predictions, dict)
            and set(predictions) == HEADS,
            "Original prediction heads mismatch."
        )

        for name, value in predictions.items():

            require(
                value.shape == (n, 42, 1)
                and np.isfinite(value).all(),
                f"Invalid prediction head: {name}"
            )

        result = pd.concat(
            [self.registry] * n,
            ignore_index=True
        )

        result.insert(
            0,
            "Input_Row",
            np.repeat(np.arange(n), 42)
        )

        result["Decision_Time"] = (
            times.repeat(42)
        )

        result["Reference_ATR15"] = (
            np.repeat(atr, 42)
        )

        validity = result[
            "Validity_Bars"
        ].to_numpy()

        # Original prediction decoding.
        result["GRU_Touch"] = (
            predictions["touch"].ravel()
        )

        result["GRU_Missed"] = (
            predictions["missed_move"].ravel()
        )

        result["GRU_Timing_Bars"] = np.clip(
            predictions["timing"].ravel()
            * validity,
            1.0,
            validity
        )

        result["GRU_MFE_ATR"] = np.expm1(
            predictions["mfe"].ravel()
        )

        result["GRU_MAE_ATR"] = np.expm1(
            predictions["mae"].ravel()
        )

        result["GRU_MFE_Points"] = (
            result["GRU_MFE_ATR"]
            * result["Reference_ATR15"]
        )

        result["GRU_MAE_Points"] = (
            result["GRU_MAE_ATR"]
            * result["Reference_ATR15"]
        )

        require(
            np.isfinite(
                result[PREDICTION_COLUMNS].to_numpy()
            ).all(),
            "Decoded predictions are not finite."
        )

        for column in ["GRU_Touch", "GRU_Missed"]:

            require(
                result[column].between(0, 1).all(),
                f"Invalid probability: {column}"
            )

        result["Fold"] = FOLD
        result["Trade_Authorized"] = False
        result["Additional_NO_TRADE_Gate"] = False
        result["DL_Direction_Override"] = False
        result["Evaluation_Outcome_Used_As_Input"] = False

        return result


def historical_test(root):

    print("=" * 70)
    print("STEP 9G.7E.2 - FROZEN ENTRY GRU INFERENCE")
    print("=" * 70)

    engine = FreshEntryGRU(root)

    reference_path = verified_path(
        root,
        "17B2",
        "GRU_Entry_Predictions.joblib",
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

    reference = reference.sort_values(
        ["Situation_Row"] + PROBE_KEYS
    ).reset_index(drop=True)

    require(
        len(reference) == 44268,
        "Historical probe count mismatch."
    )

    require(
        reference["Fold"].eq(FOLD).all(),
        "Reference fold mismatch."
    )

    require(
        reference["Partition"].eq("TRAIN").all(),
        "Unexpected reference partition."
    )

    require(
        not reference[
            "Evaluation_Outcome_Used_As_Input"
        ].any(),
        "Invalid reference provenance."
    )

    print()
    print("Evaluation situations:", len(ids))
    print("Market sequences:", X.shape)
    print("Expected probes:", len(ids) * 42)

    result = engine.predict(
        sequences=X,
        reference_atr=selected[
            "Reference_ATR15"
        ].to_numpy(),
        decision_times=selected[
            "Decision_Time"
        ].to_numpy(),
        feature_names=ready["Feature_Names"]
    )

    result["Situation_Row"] = np.repeat(
        ids, 42
    )

    result = result.sort_values(
        ["Situation_Row"] + PROBE_KEYS
    ).reset_index(drop=True)

    keys = ["Situation_Row"] + PROBE_KEYS

    require(
        np.array_equal(
            result[keys].to_numpy(),
            reference[keys].to_numpy()
        ),
        "Historical probe identity mismatch."
    )

    require(
        np.array_equal(
            pd.to_datetime(
                result["Decision_Time"], utc=True
            ).to_numpy(),
            pd.to_datetime(
                reference["Decision_Time"], utc=True
            ).to_numpy()
        ),
        "Historical decision time mismatch."
    )

    require(
        np.allclose(
            result["Reference_ATR15"],
            reference["Reference_ATR15"],
            rtol=1e-7,
            atol=1e-6
        ),
        "Reference ATR mismatch."
    )

    print()
    print("--- PREDICTION PARITY ---")

    checks = []

    for column in PREDICTION_COLUMNS:

        actual = result[column].to_numpy(
            dtype=np.float64
        )

        expected = reference[column].to_numpy(
            dtype=np.float64
        )

        # Allow minor floating-point differences
        # between frozen-model inference runs.
        tolerance = (
            1e-3
            if column.endswith("_Points")
            else 1e-5
        )

        matched = np.isclose(
            actual,
            expected,
            rtol=1e-5,
            atol=tolerance
        )

        count = int(matched.sum())

        max_error = float(
            np.max(np.abs(actual - expected))
        )

        passed = bool(matched.all())

        checks.append(passed)

        print(
            f"{column:25s} "
            f"{count}/{len(expected)} "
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

    print()
    print("=" * 70)
    print(
        "FROZEN ENTRY GRU INFERENCE:",
        "PASSED" if passed else "FAILED"
    )
    print("=" * 70)

    print("Fold:", FOLD)
    print("Evaluation situations: 1054/1054")
    print("Probe identity parity: 44268/44268")
    print(
        "Prediction columns:",
        f"{sum(checks)}/{len(checks)}"
    )

    print("Original prediction heads: 5/5")
    print("Original scaler preserved: YES")
    print("Original probe normalization: YES")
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
        "Historical Entry GRU parity failed."
    )


if __name__ == "__main__":

    ROOT = Path(__file__).resolve().parent

    historical_test(ROOT)
